// The complete tokenizer: added-token splitting → normalization → pre-tokenization →
// model → post-processing, plus decoding and chat templates.

import Foundation
import Jinja

let specialTokenAttributes: [String] = [
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
    "additional_special_tokens",
]

/// A tokenizer assembled from Hugging Face `tokenizer.json` / `tokenizer_config.json` files.
///
/// Stored properties are immutable and sendable. Shared caches synchronize internally;
/// encode scratch is lent exclusively to synchronous calls by thread-local storage.
/// `@unchecked` is required by the non-final class hierarchy. Subclasses must preserve these
/// invariants; inherited sendability does not check any state they add.
public class PreTrainedTokenizer: @unchecked Sendable, Tokenizer {
    class var decodesNormalizedAddedTokens: Bool { true }

    let model: any TokenizingModel

    public var bosToken: String? { model.bosToken }
    public var bosTokenId: Int? { model.bosTokenId }
    public var eosToken: String? { model.eosToken }
    public var eosTokenId: Int? { model.eosTokenId }
    public var unknownToken: String? { model.unknownToken }
    public var unknownTokenId: Int? { model.unknownTokenId }
    public var fuseUnknownTokens: Bool { model.fuseUnknownTokens }

    /// Every added token string (special or not).
    let addedTokens: Set<String>
    /// Added tokens flagged `special`, with their ids.
    let specialTokens: [String: Int]
    let specialTokenIds: Set<Int>

    private let preTokenizer: (any StagedPreTokenizer)?
    private let normalizer: (any ByteNormalizer)?
    private let postProcessor: (any PostProcessor)?
    private let decoder: (any Decoder)?
    private let normalizedAddedTokenSpellings: [Int: String]
    private let tokenizerConfig: Config
    private let cleanUpTokenizationSpaces: Bool

    /// Raw text → pieces, over UTF-8 bytes.
    private let pipeline: EncodePipeline
    private let scratchPool = EncodeScratchPool()
    /// The identity of the model's byte-level fast path, or `nil` when it has none and encoding
    /// goes through token strings. Only the identity is stored: the hot path has to know
    /// *whether* there is a fast path, and reading an optional existential to find out copies
    /// it, which is a pair of contended reference-count updates per encode on a shared model.
    /// Keys this tokenizer's pooled encoders, resolved once so no encode call reads the model
    /// as an existential.
    private let modelIdentity: ObjectIdentifier
    private let fastModelIdentity: ObjectIdentifier?
    /// The id-level post-processing step, resolved once at load so that encoding reads a single
    /// non-optional reference and allocates no callback.
    private let idPostProcessor: any IdPostProcessor
    /// Built on first decode: embedding and reranking apps never pay for it.
    private let byteLevelDecodeTable: Lazy<ByteLevelDecodeTable>?
    /// Immutable byte decoder plan; processes only the ids in each call.
    private let pieceDecoder: PieceDecoder?
    /// The configuration's `response_template`, compiled on first use.
    private let compiledResponseTemplate: Lazy<Result<ResponseTemplate?, any Error>>

    /// Compiled Jinja templates keyed by their source, bounded by ``chatTemplateCacheLimit``.
    private struct CompiledChatTemplate: Sendable {
        let template: Template
        var generation: GenerationTemplate?
    }
    private let compiledChatTemplates = Locked<[BinaryDistinctString: CompiledChatTemplate]>([:])

    /// Number of templates currently cached. Exposed for tests.
    var compiledChatTemplateCount: Int { compiledChatTemplates.withLock(\.count) }

    // MARK: - Initialization

    public required init(tokenizerConfig: Config, tokenizerData: Config, strict: Bool = true) throws {
        let tokenizerConfig = SpecialTokenDefaults.applying(to: tokenizerConfig)
        var addedTokens: [String: Int] = [:]
        var specialTokens: [String: Int] = [:]
        var specialTokenIds: Set<Int> = []
        var splitterTokens: [AddedTokenSplitter.Token] = []

        var normalizedTokens: [AddedTokenSplitter.Token] = []
        var normalizedSpellings: [Int: String] = [:]
        let normalizer = try NormalizerFactory.fromConfig(config: tokenizerData["normalizer"])
        let flagOverrides = AddedTokenFlags.overrides(tokenizerConfig: tokenizerConfig)
        for serialized in tokenizerData["addedTokens"].array(or: []) {
            guard let id = serialized["id"].integer() else { continue }  // malformed: token with no id
            guard let content = serialized.content.string() else { continue }  // malformed: token with no content
            let flags = flagOverrides.resolve(serialized, id: id, content: content)
            addedTokens[content] = id
            if flags.special {
                specialTokens[content] = id
                specialTokenIds.insert(id)
            }
            let normalized = flags.normalized && normalizer != nil
            let match = normalized ? normalizer!.normalize(text: content) : content
            if Self.decodesNormalizedAddedTokens, normalized, !match.utf8.elementsEqual(content.utf8) {
                normalizedSpellings[id] = match
            }
            let token = AddedTokenSplitter.Token(
                content: match,
                id: id,
                lstrip: flags.lstrip,
                rstrip: flags.rstrip,
                scalarCount: match.unicodeScalars.count,
                singleWord: flags.singleWord
            )
            if normalized { normalizedTokens.append(token) } else { splitterTokens.append(token) }
        }
        // Longest content first, so a shorter token never shadows a longer one it prefixes.
        splitterTokens.sort { $0.scalarCount > $1.scalarCount }

        normalizedAddedTokenSpellings = normalizedSpellings
        self.specialTokens = specialTokens
        self.specialTokenIds = specialTokenIds
        self.addedTokens = Set(addedTokens.keys)

        let preTokenizer = try PreTokenizerFactory.fromConfig(config: tokenizerData["preTokenizer"])
        self.preTokenizer = preTokenizer
        self.normalizer = normalizer
        let postProcessor = try PostProcessorFactory.fromConfig(config: tokenizerData["postProcessor"])
        decoder = try DecoderFactory.fromConfig(config: tokenizerData["decoder"])
        // `added_tokens_decoder` has been folded into the tokens above and is not consulted
        // again; it is by far the largest part of the configuration (one object per added token).
        if var retained = tokenizerConfig.dictionary(), retained["added_tokens_decoder"] != nil {
            retained["added_tokens_decoder"] = nil
            self.tokenizerConfig = Config(retained)
        } else {
            self.tokenizerConfig = tokenizerConfig
        }

        let preTokenizerStages = try PreTokenizerFactory.stages(preTokenizer, model: tokenizerData.model)
        let model = try TokenizerModel.from(
            tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData, addedTokens: addedTokens,
            usesByteLevelInput: preTokenizerStages.last?.shape == .byteLevel, strict: strict)
        self.model = model
        cleanUpTokenizationSpaces = Self.cleansUpTokenizationSpaces(tokenizerConfig, model: model)
        self.postProcessor = postProcessor?.bindingVocabulary(
            resolving: model.convertTokenToId, spelling: model.convertIdToToken)
        modelIdentity = ObjectIdentifier(model as AnyObject)
        fastModelIdentity = (model as? any FastTokenizingModel).map { ObjectIdentifier($0 as AnyObject) }

        // `fuse_unk` is a property of the WordPiece-style models; BPE and Unigram fuse
        // (or byte-fall-back) unknowns themselves.
        let fusesUnknown = model.fuseUnknownTokens && !(model is BPETokenizer) && !(model is UnigramTokenizer)
        pipeline = EncodePipeline(
            splitter: AddedTokenSplitter(tokens: splitterTokens),
            normalizer: normalizer ?? IdentityNormalizer(),
            normalizedSplitter: AddedTokenSplitter(tokens: normalizedTokens),
            preTokenizer: PreTokenizationRunner(stages: preTokenizerStages),
            fuseUnknownId: fusesUnknown ? model.unknownTokenId : nil
        )

        idPostProcessor = Self.makeIdPostProcessor(self.postProcessor, model: model)

        if decoder is ByteLevelDecoder, normalizedSpellings.isEmpty, let bpe = model as? BPETokenizer {
            byteLevelDecodeTable = Lazy { ByteLevelDecodeTable(vocabulary: bpe.vocab) }
        } else {
            byteLevelDecodeTable = nil
        }
        if byteLevelDecodeTable == nil,
            let shape = PieceDecodeShape.classify(decoder),
            let vocabulary = (model as? any VocabularyOwningModel)?.decodeVocabulary
        {
            let spellings = normalizedSpellings
            pieceDecoder = PieceDecoder(vocabulary: vocabulary, normalizedSpellings: spellings, shape: shape)
        } else {
            pieceDecoder = nil
        }
        let responseTemplate = tokenizerConfig["response_template"]
        compiledResponseTemplate = Lazy {
            responseTemplate.isNull() ? .success(nil) : Result { try ResponseTemplate(config: responseTemplate) }
        }
    }

    // MARK: - Pipeline stages (string API)

    func preTokenize(_ text: String, options: PreTokenizerOptions) -> [String] {
        guard let preTokenizer else { return [text] }
        return preTokenizer.preTokenize(text: text, options: options)
    }

    func normalize(_ text: String) -> String {
        guard let normalizer else { return text }
        return normalizer.normalize(text: text)
    }

    func postProcess(_ tokens: [String], addSpecialTokens: Bool = true) -> [String] {
        guard let postProcessor else { return tokens }
        return postProcessor.postProcess(tokens: tokens, tokensPair: nil, addSpecialTokens: addSpecialTokens)
    }

    func decodeTokens(_ tokens: [String]) -> [String] {
        guard let decoder else { return tokens }
        return decoder.decode(tokens: tokens)
    }

    /// Clean up a list of simple English tokenization artifacts like spaces before
    /// punctuation and abbreviated forms.
    func cleanUp(text: String) -> String {
        guard cleanUpTokenizationSpaces else { return text }
        return TokenizationCleanup.cleanUp(text)
    }

    /// Whether decoding applies `clean_up_tokenization_spaces`, as `transformers` 5 decides it:
    /// off unless requested, and never for BPE models, whose decoded text already carries its
    /// real spacing, unless `clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output`
    /// forces it (LUKE and mLUKE set that by default).
    static func cleansUpTokenizationSpaces(_ tokenizerConfig: Config, model: any TokenizingModel) -> Bool {
        guard tokenizerConfig.cleanUpTokenizationSpaces.boolean(or: false) else { return false }
        guard model is BPETokenizer else { return true }
        let forced = tokenizerConfig["clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output"]
        if let forced = forced.boolean() { return forced }
        switch tokenizerConfig.tokenizerClass.string()?.replacingOccurrences(of: "Fast", with: "") {
        case "LukeTokenizer", "MLukeTokenizer": return true
        default: return false
        }
    }

    // MARK: - Tokenization

    /// Runs `body` with a pooled scratch object.
    @inline(__always)
    private func withScratch<R>(_ body: (EncodeScratch) -> R) -> R {
        let scratch = scratchPool.take()
        defer { scratchPool.recycle(scratch) }
        return body(scratch)
    }

    public func tokenize(text: String) -> [String] {
        var copy = text
        var tokens: [String] = []
        let fuseUnknownId = pipeline.fuseUnknownId
        var sectionStart = 0
        /// Collapses runs of unknown tokens in the current section (`fuse_unk`).
        func fuse() {
            guard let fuseUnknownId, sectionStart < tokens.count else { return }
            var kept: [String] = []
            var previousIsUnknown = false
            for token in tokens[sectionStart...] {
                let isUnknown = model.convertTokenToId(token) == fuseUnknownId
                if !isUnknown || !previousIsUnknown { kept.append(token) }
                previousIsUnknown = isUnknown
            }
            tokens.removeSubrange(sectionStart...)
            tokens.append(contentsOf: kept)
        }
        withScratch { scratch in
            copy.withUTF8 { bytes in
                pipeline.run(
                    bytes, scratch: scratch,
                    onToken: { id in
                        fuse()
                        if let content = model.convertIdToToken(id) { tokens.append(content) }
                        sectionStart = tokens.count
                    },
                    onPiece: { piece, byteLevel in
                        let text = byteLevel ? ByteLevelAlphabet.encode(piece) : String(decoding: piece, as: UTF8.self)
                        tokens.append(contentsOf: model.tokenize(text: text))
                    })
            }
        }
        fuse()
        return tokens
    }

    public func encode(text: String, addSpecialTokens: Bool = true) -> [Int] {
        guard fastModelIdentity != nil else {
            return encodeViaStrings(text: text, addSpecialTokens: addSpecialTokens)
        }
        var ids = encodeWithoutPostProcessing(text: text)
        applyPostProcessor(to: &ids, addSpecialTokens: addSpecialTokens)
        return ids
    }

    /// Encodes a sequence pair through the tokenizer's pair template, which is what a
    /// cross-encoder reranker or a sentence-pair classifier expects.
    ///
    /// - Throws: ``TokenizerError/unsupportedComponent(_:)`` when the tokenizer's post-processor
    ///   has no pair form, rather than returning a plausible-looking concatenation.
    public func encode(text: String, textPair: String, addSpecialTokens: Bool = true) throws -> TokenEncoding {
        let first = encodeWithoutPostProcessing(text: text)
        let second = encodeWithoutPostProcessing(text: textPair)
        guard let pair = idPostProcessor.postProcess(ids: first, pair: second, addSpecialTokens: addSpecialTokens)
        else {
            throw TokenizerError.unsupportedComponent("sequence pairs for this tokenizer's post-processor")
        }
        return TokenEncoding(text: text, textPair: textPair, pair: pair)
    }

    /// Encodes with source alignment, without changing the IDs-only encode path.
    public func encode(text: String, addSpecialTokens: Bool = true, withOffsets: Bool) throws -> TokenEncoding {
        guard withOffsets else {
            return TokenEncoding(text: text, ids: encode(text: text, addSpecialTokens: addSpecialTokens))
        }
        var tokens = try withOffsetEncoder { try pipeline.encode(text, encoder: $0) }
        if let postProcessor {
            tokens = try postProcessor.processOffsets(
                tokens, text: text, addSpecialTokens: addSpecialTokens,
                resolve: model.convertTokenToId, spelling: convertIdToToken)
        }
        return TokenEncoding(text: text, tokens: tokens)
    }

    /// Runs `body` with this thread's pooled source-alignment encoder, bracketing the call so
    /// that shared resources are held for its duration only.
    private func withOffsetEncoder<R>(_ body: (OffsetModelEncoder) throws -> R) throws -> R {
        let scratch = scratchPool.take()
        defer { scratchPool.recycle(scratch) }
        let encoder = try scratch.offsetEncoder(identity: modelIdentity) {
            try OffsetModelEncoder(model: model)
        }
        encoder.begin()
        defer { encoder.finish() }
        return try body(encoder)
    }

    /// Runs the pipeline up to (excluding) the post-processor.
    func encodeWithoutPostProcessing(text: String) -> [Int] {
        withEncoder { encoder, scratch in
            pipeline.encode(text, encoder: encoder, scratch: scratch)
        } ?? encodeViaTokenStrings(text: text)
    }

    /// Runs `body` with this tokenizer's pooled scratch and the model's pooled encoder, or
    /// returns `nil` when the model has no byte-level fast path.
    @inline(__always)
    private func withEncoder<R>(_ body: (PieceEncoder, EncodeScratch) -> R) -> R? {
        guard let identity = fastModelIdentity else { return nil }
        let scratch = scratchPool.take()
        defer { scratchPool.recycle(scratch) }
        // The model is cast only when the scratch has no encoder for it yet, so the cached path
        // copies no existential.
        let encoder = scratch.encoder(
            identity: identity, make: { (model as? any FastTokenizingModel)?.makeEncoder() })
        guard let encoder else { return nil }
        encoder.begin()
        defer { encoder.finish() }
        return body(encoder, scratch)
    }

    /// The reference path for a model with no byte-level encoder: token strings mapped through
    /// the vocabulary.
    private func encodeViaTokenStrings(text: String) -> [Int] {
        tokenize(text: text).compactMap { model.convertTokenToId($0) }
    }

    /// Applies the configured post-processor to a sequence of ids.
    func applyPostProcessor(to ids: inout [Int], addSpecialTokens: Bool) {
        idPostProcessor.postProcess(ids: &ids, addSpecialTokens: addSpecialTokens)
    }

    /// Resolves the id-level post-processing step: the processor's own, bound to this
    /// vocabulary, a string round-trip when it has none, or nothing when the tokenizer
    /// declares no post-processor at all.
    private static func makeIdPostProcessor(
        _ postProcessor: (any PostProcessor)?, model: any TokenizingModel
    ) -> any IdPostProcessor {
        guard let postProcessor else { return NoIdPostProcessing() }
        let sequenceIsFast = (postProcessor as? SequenceProcessing)?.supportsFastPath ?? true
        guard sequenceIsFast, let idProcessor = postProcessor as? any IdPostProcessor else {
            return StringIdPostProcessing(processor: postProcessor, model: model)
        }
        return idProcessor.bound { model.convertTokenToId($0) }
    }

    /// Reference pipeline over token strings (used for models without a fast path).
    private func encodeViaStrings(text: String, addSpecialTokens: Bool) -> [Int] {
        postProcess(tokenize(text: text), addSpecialTokens: addSpecialTokens).compactMap { model.convertTokenToId($0) }
    }

    public func encode(text: String) -> [Int] {
        encode(text: text, addSpecialTokens: true)
    }

    // MARK: - Decoding

    public func decode(tokens: [Int], skipSpecialTokens: Bool = false) -> String {
        if let byteLevelDecodeTable {
            guard !tokens.isEmpty else { return "" }
            return byteLevelDecodeTable.value.decode(
                tokens, skipping: skipSpecialTokens ? specialTokenIds : [], cleanup: cleanUpTokenizationSpaces)
        }

        if let pieceDecoder {
            guard !tokens.isEmpty else { return "" }
            return pieceDecoder.decode(
                tokens, skipping: skipSpecialTokens ? specialTokenIds : [], cleanup: cleanUpTokenizationSpaces)
        }

        var tokenStrings: [String] = []
        tokenStrings.reserveCapacity(tokens.count)
        for id in tokens {
            if skipSpecialTokens, specialTokenIds.contains(id) { continue }
            if let token = convertIdToToken(id) {
                tokenStrings.append(token)
            }
        }
        guard let decoder else { return cleanUp(text: tokenStrings.joined(separator: " ")) }
        return cleanUp(text: decoder.decode(tokens: tokenStrings).joined())
    }

    public func convertTokenToId(_ token: String) -> Int? {
        model.convertTokenToId(token)
    }

    public func convertIdToToken(_ id: Int) -> String? {
        normalizedAddedTokenSpellings[id] ?? model.convertIdToToken(id)
    }

    // MARK: - Chat templates

    public var hasChatTemplate: Bool {
        !tokenizerConfig.chatTemplate.isNull()
    }

    public var responseTemplate: ResponseTemplate? {
        get throws { try compiledResponseTemplate.value.get() }
    }

    /// A tokenizer declares one template, or a handful when the config names several. Callers
    /// may also pass literal templates, so the cache is bounded: without a limit, a caller that
    /// renders a freshly built template per request would retain every one of them.
    static let chatTemplateCacheLimit = 16

    private func compiledTemplate(for source: String) throws -> Template {
        let key = BinaryDistinctString(source)
        if let cached = compiledChatTemplates.withLock({ $0[key]?.template }) {
            return cached
        }
        // Compile outside the lock; a concurrent duplicate compilation is harmless.
        let normalized = source.replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        let compiled = try Template(normalized, with: .init(lstripBlocks: true, trimBlocks: true))
        return compiledChatTemplates.withLock { cache in
            if let cached = cache[key] { return cached.template }
            // Templates are interchangeable once compiled, so dropping the whole cache is as
            // good as evicting one entry and keeps the common single-template path allocation
            // free. Reaching the limit at all means the caller is not reusing templates.
            if cache.count >= Self.chatTemplateCacheLimit { cache.removeAll(keepingCapacity: true) }
            cache[key] = CompiledChatTemplate(template: compiled)
            return compiled
        }
    }

    private func compiledGenerationTemplate(for source: String) throws -> GenerationTemplate {
        let key = BinaryDistinctString(source)
        if let cached = compiledChatTemplates.withLock({ $0[key]?.generation }) { return cached }
        // Share the same bounded cache and compile only on the opt-in mask path.
        _ = try compiledTemplate(for: source)
        let compiled = try GenerationTemplate(source: source)
        return compiledChatTemplates.withLock { cache in
            if let cached = cache[key]?.generation { return cached }
            cache[key]?.generation = compiled
            return compiled
        }
    }

    public func applyChatTemplate(messages: [Message]) throws -> [Int] {
        try applyChatTemplate(messages: messages, addGenerationPrompt: true)
    }

    public func applyChatTemplate(messages: [Message], tools: [ToolSpec]? = nil) throws -> [Int] {
        try applyChatTemplate(messages: messages, addGenerationPrompt: true, tools: tools)
    }

    public func applyChatTemplate(
        messages: [Message],
        tools: [ToolSpec]? = nil,
        additionalContext: [String: any Sendable]? = nil
    ) throws -> [Int] {
        try applyChatTemplate(
            messages: messages, addGenerationPrompt: true, tools: tools, additionalContext: additionalContext)
    }

    public func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] {
        try applyChatTemplate(messages: messages, chatTemplate: chatTemplate, addGenerationPrompt: true)
    }

    public func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] {
        try applyChatTemplate(messages: messages, chatTemplate: .literal(chatTemplate), addGenerationPrompt: true)
    }

    public func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateArgument? = nil,
        addGenerationPrompt: Bool = false,
        truncation: Bool = false,
        maxLength: Int? = nil,
        tools: [ToolSpec]? = nil
    ) throws -> [Int] {
        try applyChatTemplate(
            messages: messages, chatTemplate: chatTemplate, addGenerationPrompt: addGenerationPrompt,
            truncation: truncation,
            maxLength: maxLength, tools: tools, additionalContext: nil
        )
    }

    /// Renders the chat template to a string without tokenizing it.
    ///
    /// When `additionalContext` asks for a continuation (see ``ChatTemplateContinuation/key``),
    /// the prompt ends inside the final message instead of opening a new turn, and the request
    /// never reaches the template. A continued prompt carries no generation prompt: the model
    /// continues the message it is given, so a caller that asks for both gets the continuation.
    /// Only an assistant message continues: a conversation that ends with anything else renders as
    /// usual, so a caller that keeps the request in a context cannot make a tool result or a user
    /// turn swallow the prompt.
    public func renderChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateArgument? = nil,
        addGenerationPrompt: Bool = false,
        tools: [ToolSpec]? = nil,
        additionalContext: [String: any Sendable]? = nil
    ) throws -> String {
        let template = try compiledTemplate(for: try selectChatTemplate(chatTemplate, tools: tools))
        let continues = ChatTemplateContinuation.isRequested(additionalContext)
        let context = ChatTemplateContinuation.withoutRequest(additionalContext)

        guard continues, messages.last?["role"] as? String == "assistant" else {
            return try template.render(
                chatContext(
                    messages: messages, addGenerationPrompt: addGenerationPrompt,
                    tools: tools, additionalContext: context))
        }

        // A continued prompt ends inside the final message, so it carries no generation prompt.
        let marked = try ChatTemplateContinuation.marking(messages)
        let rendered = try template.render(
            chatContext(
                messages: marked.messages, addGenerationPrompt: false,
                tools: tools, additionalContext: context))
        return try ChatTemplateContinuation.prompt(rendered, finalText: marked.text)
    }

    private func chatContext(
        messages: [Message], addGenerationPrompt: Bool, tools: [ToolSpec]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [String: Jinja.Value] {
        var context: [String: Jinja.Value] = try [
            "messages": .array(messages.map { try ChatTemplateValue.make($0) }),
            "add_generation_prompt": .boolean(addGenerationPrompt),
        ]
        if let tools {
            context["tools"] = try .array(tools.map { try ChatTemplateValue.make($0) })
        }
        if let additionalContext {
            // Extra template context, e.g. `tools_in_user_message` for Llama 3.1 / 3.2.
            for (key, value) in additionalContext {
                context[key] = try ChatTemplateValue.make(value)
            }
        }

        for (key, value) in tokenizerConfig.dictionary(or: [:]) {
            guard specialTokenAttributes.contains(key.string), !value.isNull() else { continue }
            if let stringValue = value.string() {
                context[key.string] = .string(stringValue)
            } else if let dictionary = value.dictionary() {
                if let addedTokenString = addedTokenAsString(Config(dictionary)) {
                    context[key.string] = .string(addedTokenString)
                }
            } else if let array: [String] = value.get() {
                context[key.string] = .array(array.map { .string($0) })
            } else {
                context[key.string] = try Value(any: value)
            }
        }

        return context
    }

    public func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateArgument? = nil,
        addGenerationPrompt: Bool = false,
        truncation: Bool = false,
        maxLength: Int? = nil,
        tools: [ToolSpec]? = nil,
        additionalContext: [String: any Sendable]? = nil
    ) throws -> [Int] {
        if let maxLength, maxLength < 0 {
            throw TokenizerError.invalidConfiguration("maxLength must be nonnegative")
        }
        if let limit = tokenizerConfig.modelMaxLength.integer(), limit < 0 {
            throw TokenizerError.invalidConfiguration("model_max_length must be nonnegative")
        }
        let rendered = try renderChatTemplate(
            messages: messages, chatTemplate: chatTemplate, addGenerationPrompt: addGenerationPrompt, tools: tools,
            additionalContext: additionalContext
        )
        var encodedTokens = encode(text: rendered, addSpecialTokens: false)
        var maxLength = maxLength ?? encodedTokens.count
        maxLength = min(maxLength, tokenizerConfig.modelMaxLength.integer() ?? maxLength)
        if encodedTokens.count > maxLength, truncation {
            encodedTokens = Array(encodedTokens.prefix(maxLength))
        }
        return encodedTokens
    }

    private func selectChatTemplate(_ chatTemplate: ChatTemplateArgument?, tools: [ToolSpec]?) throws -> String {
        if let chatTemplate, case let .literal(template) = chatTemplate {
            return template
        }

        let valueFromConfig: Config = tokenizerConfig.chatTemplate
        if let arrayValue = valueFromConfig.array() {
            var templateDict: [String: String] = [:]
            for item in arrayValue {
                guard let name = item["name"].string(), let template = item["template"].string() else { continue }
                templateDict[name] = template
            }
            if let chatTemplate, case let .name(name) = chatTemplate {
                guard let match = templateDict[name] else {
                    throw TokenizerError.chatTemplate(
                        "No chat template named \"\(name)\" was found in the tokenizer config")
                }
                return match
            }
            if let tools, !tools.isEmpty, let toolUse = templateDict["tool_use"] {
                return toolUse
            }
            if let defaultTemplate = templateDict["default"] {
                return defaultTemplate
            }
        } else if let stringValue = valueFromConfig.string() {
            return stringValue
        }
        throw TokenizerError.missingChatTemplate
    }
}

// MARK: - Opt-in encoding and streaming

extension PreTrainedTokenizer {
    /// Truncates the input sequence before inserting the configured special tokens.
    public func encode(
        text: String, addSpecialTokens: Bool, truncation: TokenTruncation, withOffsets: Bool
    ) throws -> TokenEncoding {
        let maxLength = truncation.maxLength
        let truncationSide = truncation.side
        guard maxLength >= 0 else {
            throw TokenizerError.invalidConfiguration("maxLength must be nonnegative")
        }
        // Every supported single-sequence processor has affine output size. Probe only
        // on this opt-in path; this also handles repeated A and composed processors.
        func processed(_ tokens: [AlignedToken]) throws -> [AlignedToken] {
            try postProcessor?.processOffsets(
                tokens, addSpecialTokens: addSpecialTokens,
                resolve: model.convertTokenToId, spelling: convertIdToToken) ?? tokens
        }
        let overhead = try processed([]).count
        let copies = try processed([AlignedToken(id: 0, offset: nil)]).count - overhead
        guard maxLength >= overhead else {
            throw TokenizerError.invalidConfiguration(
                "maxLength is smaller than the required special-token count (\(overhead))")
        }
        let budget = copies > 0 ? (maxLength - overhead) / copies : 0
        if withOffsets {
            var tokens = try withOffsetEncoder { try pipeline.encode(text, encoder: $0) }
            tokens.truncate(to: budget, side: truncationSide)
            if let postProcessor {
                tokens = try postProcessor.processOffsets(
                    tokens, text: text, addSpecialTokens: addSpecialTokens,
                    resolve: model.convertTokenToId, spelling: convertIdToToken)
            }
            return TokenEncoding(text: text, tokens: tokens)
        }
        var ids = encodeWithoutPostProcessing(text: text)
        ids.truncate(to: budget, side: truncationSide)
        applyPostProcessor(to: &ids, addSpecialTokens: addSpecialTokens)
        return TokenEncoding(text: text, ids: ids)
    }

    public func makeStreamDecoder(skipSpecialTokens: Bool = false) -> TokenStreamDecoder {
        TokenStreamDecoder(
            tokenizer: self, skipSpecialTokens: skipSpecialTokens, decoder: decoder,
            table: byteLevelDecodeTable?.value,
            pieces: pieceDecoder,
            cleanup: cleanUpTokenizationSpaces, skipped: specialTokenIds)
    }

    /// Encodes a conversation and marks the assistant content its template generates.
    ///
    /// A continued prompt cannot carry a mask: the mask would cover a message the model never
    /// finished. `transformers` refuses the same combination.
    public func encodeChatTemplateWithAssistantMask(
        messages: [Message], chatTemplate: ChatTemplateArgument? = nil, addGenerationPrompt: Bool = false,
        maxLength: Int? = nil, tools: [ToolSpec]? = nil, additionalContext: [String: any Sendable]? = nil
    ) throws -> ChatTemplateEncoding {
        if let maxLength, maxLength < 0 {
            throw TokenizerError.invalidConfiguration("maxLength must be nonnegative")
        }
        if ChatTemplateContinuation.isRequested(additionalContext) {
            throw TokenizerError.chatTemplate("A continued prompt cannot carry an assistant mask.")
        }
        let source = try selectChatTemplate(chatTemplate, tools: tools)
        let annotated = try compiledGenerationTemplate(for: source)
        let context = try chatContext(
            messages: messages, addGenerationPrompt: addGenerationPrompt,
            tools: tools, additionalContext: additionalContext)
        let rendered = try compiledTemplate(for: source).render(context)
        let ranges = try annotated.ranges(context: context, expected: rendered)
        var encoding = try encode(text: rendered, addSpecialTokens: false, withOffsets: true)
        if let maxLength, encoding.ids.count > maxLength {
            encoding = try TokenEncoding(
                text: rendered, ids: Array(encoding.ids.prefix(maxLength)),
                offsets: encoding.offsets.map { Array($0.prefix(maxLength)) })
        }
        return ChatTemplateEncoding(encoding: encoding, generationRanges: ranges)
    }
}

// MARK: - Byte-level decode table

/// Precomputed raw bytes for every vocabulary id of a byte-level tokenizer, so decoding is a
/// concatenation of byte slices followed by one UTF-8 validation pass.
final class ByteLevelDecodeTable: Sendable {
    private let storage: [UInt8]
    private let offsets: [UInt32]
    private let count: Int

    init(vocabulary: Vocabulary) {
        count = vocabulary.count
        var storage: [UInt8] = []
        var offsets = [UInt32](repeating: 0, count: count + 1)
        // A decoded token is never longer than its byte-level spelling, so the vocabulary's
        // own storage is an upper bound and the table is filled without a single reallocation.
        storage.reserveCapacity(vocabulary.withStorage { bytes, _ in bytes.count })
        for id in 0..<count {
            offsets[id] = UInt32(storage.count)
            guard vocabulary.contains(id: id) else { continue }
            vocabulary.withBytes(of: id) { bytes in
                let start = storage.count
                var i = 0
                while i < bytes.count {
                    let (value, width) = UTF8Cursor.decode(bytes, at: i)
                    if value <= ByteLevelAlphabet.maxScalar, ByteLevelAlphabet.scalarToByte[Int(value)] >= 0 {
                        storage.append(UInt8(ByteLevelAlphabet.scalarToByte[Int(value)]))
                    } else {
                        // One scalar outside the alphabet makes the entire token literal.
                        storage.removeSubrange(start...)
                        storage.append(contentsOf: bytes)
                        return
                    }
                    i += width
                }
            }
        }
        offsets[count] = UInt32(storage.count)
        self.storage = storage.trimmed()
        self.offsets = offsets
    }

    func withBytes<R>(for id: Int, _ body: (UnsafeBufferPointer<UInt8>) -> R) -> R {
        storage.withUnsafeBufferPointer { buffer in
            guard id >= 0, id < count else { return body(UnsafeBufferPointer(start: nil, count: 0)) }
            return body(UnsafeBufferPointer(rebasing: buffer[Int(offsets[id])..<Int(offsets[id + 1])]))
        }
    }

    func appendBytes(for id: Int, into bytes: inout [UInt8]) {
        guard id >= 0, id < count else { return }
        bytes.append(contentsOf: storage[Int(offsets[id])..<Int(offsets[id + 1])])
    }

    func decode(_ ids: [Int], skipping skipped: Set<Int>, cleanup: Bool = false) -> String {
        storage.withUnsafeBufferPointer { buffer in
            // Token inspection needs no concatenation buffer, including for partial UTF-8.
            if ids.count == 1, !cleanup {
                let id = ids[0]
                guard id >= 0, id < count, !skipped.contains(id) else { return "" }
                return String(decoding: buffer[Int(offsets[id])..<Int(offsets[id + 1])], as: UTF8.self)
            }

            // Size the final string exactly instead of growing a temporary byte array and
            // copying it again. Validation still happens after concatenation: adjacent
            // tokens may supply separate bytes of the same Unicode scalar.
            var capacity = 0
            for id in ids {
                guard id >= 0, id < count else { continue }
                if !skipped.isEmpty, skipped.contains(id) { continue }
                capacity += Int(offsets[id + 1] - offsets[id])
            }
            guard capacity > 0 else { return "" }
            return String(unsafeUninitializedCapacity: capacity) { output in
                var written = 0
                for id in ids {
                    guard id >= 0, id < count else { continue }
                    if !skipped.isEmpty, skipped.contains(id) { continue }
                    let lo = Int(offsets[id])
                    let length = Int(offsets[id + 1]) - lo
                    if length > 0 {
                        (output.baseAddress! + written).initialize(from: buffer.baseAddress! + lo, count: length)
                        written += length
                    }
                }
                if cleanup, written > 0 {
                    written = TokenizationCleanup.compact(output.baseAddress!, count: written, wordPiece: false)
                }
                return written
            }
        }
    }
}

// MARK: - Cleanup

enum TokenizationCleanup {
    static let replacements: [(pattern: [UInt8], replacement: [UInt8])] = [
        (" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","),
        (" ' ", "'"), (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re"),
    ].map { (Array($0.0.utf8), Array($0.1.utf8)) }

    /// Replacement bytes indexed for ``matchAt``: punctuation, `'`, `n't`, `'m`, `'s`, `'ve`,
    /// `'re`, and the WordPiece ` don't`.
    private static let dot = [UInt8(ascii: ".")]
    private static let question = [UInt8(ascii: "?")]
    private static let exclamation = [UInt8(ascii: "!")]
    private static let comma = [UInt8(ascii: ",")]
    private static let apostrophe = [UInt8(ascii: "'")]
    private static let nt = Array("n't".utf8)
    private static let m = Array("'m".utf8)
    private static let s = Array("'s".utf8)
    private static let ve = Array("'ve".utf8)
    private static let re = Array("'re".utf8)
    private static let dont = Array(" don't".utf8)

    /// Sequentially applies the classic `clean_up_tokenization_spaces` replacements.
    static func cleanUp(_ text: String, wordPiece: Bool = false) -> String {
        // Quick reject: every pattern starts with a space followed by one of `.?!,'n`.
        var candidate = false
        var previousWasSpace = false
        for b in text.utf8 {
            if previousWasSpace {
                switch b {
                case UInt8(ascii: "."), UInt8(ascii: "?"), UInt8(ascii: "!"), UInt8(ascii: ","), UInt8(ascii: "'"),
                    UInt8(ascii: "n"):
                    candidate = true
                case UInt8(ascii: "d"):
                    candidate = wordPiece
                default:
                    break
                }
                if candidate { break }
            }
            previousWasSpace = b == UInt8(ascii: " ")
        }
        guard candidate else { return text }

        return String(decoding: cleanUp(Array(text.utf8), wordPiece: wordPiece), as: UTF8.self)
    }

    /// Applies the ordered replacements in place. Punctuation and spaced apostrophes run
    /// first: an apostrophe replacement can create a contraction such as `" n't"` or `" 's"`
    /// that the second pass must see. Every rule shortens its match.
    static func cleanUp(_ bytes: [UInt8], wordPiece: Bool = false) -> [UInt8] {
        guard
            bytes.withUnsafeBufferPointer({ buffer in
                guard let base = buffer.baseAddress else { return false }
                return hasCandidate(base, count: buffer.count, wordPiece: wordPiece)
            })
        else { return bytes }
        var copy = bytes
        let written = copy.withUnsafeMutableBufferPointer { buffer -> Int in
            guard let base = buffer.baseAddress else { return 0 }
            return compact(base, count: buffer.count, wordPiece: wordPiece)
        }
        guard written != bytes.count else { return bytes }
        copy.removeSubrange(written..<copy.count)
        return copy
    }

    /// Compacts `count` initialized bytes in place. Returns the number that remain.
    static func compact(_ base: UnsafeMutablePointer<UInt8>, count: Int, wordPiece: Bool) -> Int {
        guard hasCandidate(base, count: count, wordPiece: wordPiece) else { return count }
        let written = compactPass(base, count: count, wordPiece: wordPiece, contractions: false)
        return compactPass(base, count: written, wordPiece: wordPiece, contractions: true)
    }

    /// Reject ordinary text before allocating a copy or running the replacement passes.
    private static func hasCandidate(_ base: UnsafePointer<UInt8>, count: Int, wordPiece: Bool) -> Bool {
        guard count >= 2 else { return false }
        for i in 0..<(count - 1) where base[i] == UInt8(ascii: " ") {
            switch base[i + 1] {
            case UInt8(ascii: "."), UInt8(ascii: "?"), UInt8(ascii: "!"), UInt8(ascii: ","),
                UInt8(ascii: "'"), UInt8(ascii: "n"):
                return true
            case UInt8(ascii: "d") where wordPiece:
                return true
            default:
                break
            }
        }
        return false
    }

    private static func compactPass(
        _ base: UnsafeMutablePointer<UInt8>, count: Int, wordPiece: Bool, contractions: Bool
    ) -> Int {
        guard count >= 2 else { return count }
        var read = 0
        var write = 0
        while read < count {
            if let (length, replacement) = matchAt(base, read, count, wordPiece: wordPiece, contractions: contractions)
            {
                replacement.withUnsafeBufferPointer { source in
                    if let start = source.baseAddress, source.count > 0 {
                        (base + write).update(from: start, count: source.count)
                    }
                }
                write += replacement.count
                read += length
            } else if write == read {
                read += 1
                write += 1
            } else {
                base[write] = base[read]
                write += 1
                read += 1
            }
        }
        return write
    }

    /// The rule matching at `i` in the selected group, or `nil`.
    @inline(__always)
    private static func matchAt(
        _ base: UnsafePointer<UInt8>, _ i: Int, _ n: Int, wordPiece: Bool, contractions: Bool
    ) -> (length: Int, replacement: [UInt8])? {
        guard base[i] == UInt8(ascii: " "), i + 1 < n else { return nil }
        switch base[i + 1] {
        case UInt8(ascii: ".") where !contractions:
            return (2, dot)
        case UInt8(ascii: "?") where !contractions:
            return (2, question)
        case UInt8(ascii: "!") where !contractions:
            return (2, exclamation)
        case UInt8(ascii: ",") where !contractions:
            return (2, comma)
        case UInt8(ascii: "'"):
            guard i + 2 < n else { return nil }
            switch base[i + 2] {
            case UInt8(ascii: " ") where !contractions:
                // The trailing space of `" ' "` can begin a punctuation rule, which runs in an
                // earlier pass and so wins even though it starts later. Every other rule that
                // could start there runs in a later pass and loses to this one.
                if i + 3 < n,
                    [UInt8(ascii: "."), UInt8(ascii: "?"), UInt8(ascii: "!"), UInt8(ascii: ",")]
                        .contains(base[i + 3])
                {
                    return nil
                }
                return (3, apostrophe)
            case UInt8(ascii: "m") where contractions:
                return (3, m)
            case UInt8(ascii: "s") where contractions:
                return (3, s)
            case UInt8(ascii: "v") where contractions && i + 3 < n && base[i + 3] == UInt8(ascii: "e"):
                return (4, ve)
            case UInt8(ascii: "r") where contractions && i + 3 < n && base[i + 3] == UInt8(ascii: "e"):
                return (4, re)
            default:
                return nil
            }
        case UInt8(ascii: "n") where contractions:
            guard i + 3 < n, base[i + 2] == UInt8(ascii: "'"), base[i + 3] == UInt8(ascii: "t") else {
                return nil
            }
            return (4, nt)
        case UInt8(ascii: "d") where contractions && wordPiece:
            guard i + 6 < n,
                base[i + 2] == UInt8(ascii: "o"),
                base[i + 3] == UInt8(ascii: " "),
                base[i + 4] == UInt8(ascii: "n"),
                base[i + 5] == UInt8(ascii: "o"),
                base[i + 6] == UInt8(ascii: "t")
            else { return nil }
            return (7, dont)
        default:
            return nil
        }
    }
}
