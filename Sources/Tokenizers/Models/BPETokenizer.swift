// Byte-Pair Encoding model. Symbols are token ids; merges resolve through ``MergeTable`` keyed on
// `(leftId, rightId)`. Merge operands and products must belong to the model vocabulary.
// Short words use a linear lowest-rank loop, long words a heap with lazy deletion; both pick the lowest rank first, leftmost on ties.

import Foundation

/// A pair of token strings used in BPE merge tables (kept for API compatibility).
struct BytePair: Hashable, Sendable {
    let a: String
    let b: String

    init(_ a: String, _ b: String) {
        self.a = a
        self.b = b
    }

    init(tuple: [String]) {
        a = tuple[0]
        b = tuple[1]
    }
}

/// `@unchecked Sendable`: the symbol tables are filled during initialization and read-only
/// afterwards. They are raw buffers owned by the instance so the per-symbol loops never touch a
/// reference count shared between concurrent encodes.
final class BPETokenizer: PreTrainedTokenizerModel, FastTokenizingModel, @unchecked Sendable {
    let vocab: Vocabulary
    let modelVocabulary: ModelVocabulary
    let merges: MergeTable

    /// Ids of the single-alphabet-character tokens for every byte value (`-1` if missing).
    let byteSymbolIds: UnsafeBufferPointer<Int32>
    /// Ids of single-scalar tokens for scalars below `scalarTableLimit` (`-1` if missing).
    let scalarSymbolIds: UnsafeBufferPointer<Int32>
    static let scalarTableLimit: UInt32 = 0x800
    /// Ids of `<0xNN>` byte-fallback tokens (`-1` if missing).
    let hexaTokenIds: UnsafeBufferPointer<Int32>

    deinit {
        byteSymbolIds.deallocate()
        scalarSymbolIds.deallocate()
        hexaTokenIds.deallocate()
    }

    private static func owned(_ values: [Int32]) -> UnsafeBufferPointer<Int32> {
        let buffer = UnsafeMutableBufferPointer<Int32>.allocate(capacity: values.count)
        _ = buffer.initialize(from: values)
        return UnsafeBufferPointer(buffer)
    }

    /// Number of symbol IDs in the shared vocabulary.
    let symbolCount: Int

    /// `true` when a long SentencePiece "word" (e.g. a whole section of Llama-2 / Mistral /
    /// Phi-3 / Gemma input) can be encoded chunk by chunk at `▁` word starts — exactly, and
    /// with cache hits. Every BPE output token is a merge product, so a merge can only span a
    /// `▁` boundary if its product string contains `▁` in a non-initial position (outside a
    /// run of `▁`). Such products are rare (gemma-4 has exactly one, `>▁</`); they are kept in
    /// ``metaspaceChunkGuards`` and a boundary is left uncut whenever one of them occurs
    /// across it. Interior-`▁` vocabulary entries that no merge produces are unreachable and
    /// irrelevant.
    let metaspaceChunking: Bool
    /// Merge products with an interior `▁`, as UTF-8, with the offset of that `▁`.
    let metaspaceChunkGuards: [(bytes: [UInt8], offset: Int)]
    /// Above this many guards, chunking is disabled rather than checked per boundary.
    static let maxMetaspaceChunkGuards = 16

    /// The total number of tokens in the vocabulary.
    var vocabCount: Int { vocab.populatedCount }

    let bosToken: String?
    let bosTokenId: Int?
    let eosToken: String?
    let eosTokenId: Int?
    let unknownToken: String?
    let unknownTokenId: Int?
    /// Segmentation fallback from model.unk_token; wrapper special-token metadata is separate.
    let modelUnknownTokenId: Int?
    let fuseUnknownTokens: Bool
    let byteFallback: Bool
    let continuingPrefix: String
    let endSuffix: String
    let ignoreMerges: Bool
    var hasAffixes: Bool { !continuingPrefix.isEmpty || !endSuffix.isEmpty }

    /// Pretoken → ids memo, shared across calls (see ``PretokenCache``).
    let cache = PretokenCache()

    // MARK: - Construction

    /// Interns merge pairs into the integer table. Pieces are looked up by UTF-8 bytes so
    /// merge products never allocate a concatenated `String`.
    private struct MergeIntern {
        let vocab: ModelVocabulary
        let prefixBytes: [UInt8]
        var table: MergeTableBuilder
        /// Scratch for the merge product. Owned storage rather than an `Array` so that
        /// concatenating a pair, once per merge rank, costs no uniqueness check and no
        /// bounds checks.
        private let concat = PageBuffer<UInt8>(capacity: 256)
        var chunkingSafe: Bool
        var guards: [(bytes: [UInt8], offset: Int)] = []

        init(
            vocab: ModelVocabulary, continuingPrefix: String, endSuffix: String, ignoreMerges: Bool,
            expectedCount: Int
        ) {
            self.vocab = vocab
            prefixBytes = continuingPrefix.isEmpty ? [] : Array(continuingPrefix.utf8)
            table = MergeTableBuilder(expectedCount: expectedCount)
            chunkingSafe =
                vocab.id(of: sentencePieceUnderline) != nil && continuingPrefix.isEmpty && endSuffix.isEmpty
                && !ignoreMerges
        }

        func requireSymbol(_ bytes: UnsafeBufferPointer<UInt8>) throws -> Int32 {
            let id = vocab.id(of: bytes)
            guard id >= 0 else { try absent(bytes) }
            return id
        }

        private func absent(_ bytes: UnsafeBufferPointer<UInt8>) throws -> Never {
            throw TokenizerError.invalidConfiguration(
                "BPE merge token `\(String(decoding: bytes, as: UTF8.self))` is absent from the model vocabulary")
        }

        /// Writes the merge product into the scratch buffer and returns it.
        private func product(
            left leftBytes: UnsafeBufferPointer<UInt8>, right rightBytes: UnsafeBufferPointer<UInt8>
        ) -> UnsafeBufferPointer<UInt8> {
            let skip = BPETokenizer.prefixSkip(right: rightBytes, prefix: prefixBytes)
            let total = leftBytes.count + max(rightBytes.count - skip, 0)
            let write = concat.reserveTail(total)
            BPETokenizer.concatenate(left: leftBytes, right: rightBytes, skip: skip, into: write)
            return UnsafeBufferPointer(start: write, count: total)
        }

        mutating func add(
            left leftBytes: UnsafeBufferPointer<UInt8>, right rightBytes: UnsafeBufferPointer<UInt8>, rank: Int
        ) throws {
            let left = try requireSymbol(leftBytes)
            let right = try requireSymbol(rightBytes)
            let product = product(left: leftBytes, right: rightBytes)
            table.insert(
                left: left, right: right, rank: UInt32(rank), merged: try requireSymbol(product))
            if chunkingSafe { addGuards(product) }
        }

        /// Fills one rank from ids resolved ahead of time, re-deriving only what the fast
        /// pass deliberately left out.
        mutating func add(
            resolved: ResolvedMerge, left leftBytes: UnsafeBufferPointer<UInt8>,
            right rightBytes: UnsafeBufferPointer<UInt8>, rank: Int
        ) throws {
            guard resolved.left >= 0 else { try absent(leftBytes) }
            guard resolved.right >= 0 else { try absent(rightBytes) }
            guard resolved.merged >= 0 else { try absent(product(left: leftBytes, right: rightBytes)) }
            table.insert(left: resolved.left, right: resolved.right, rank: UInt32(rank), merged: resolved.merged)
            if chunkingSafe, resolved.guarded {
                addGuards(product(left: leftBytes, right: rightBytes))
            }
        }

        /// Records the boundaries inside a merge product that a metaspace chunk must not cut.
        /// The scan rejects the overwhelming majority of products on their first byte triple.
        private mutating func addGuards(_ product: UnsafeBufferPointer<UInt8>) {
            guard BPETokenizer.hasInteriorMetaspace(product) else { return }
            let bytes = Array(product)
            for offset in BPETokenizer.interiorMetaspaceOffsets(product) {
                if !guards.contains(where: { $0.offset == offset && $0.bytes == bytes }) {
                    guards.append((bytes, offset))
                }
            }
            if guards.count > BPETokenizer.maxMetaspaceChunkGuards {
                chunkingSafe = false
                guards.removeAll(keepingCapacity: false)
            }
        }

        func finish() -> (table: MergeTable, symbolCount: Int, chunking: Bool, guards: [(bytes: [UInt8], offset: Int)])
        {
            (table.build(), vocab.vocabulary.count, chunkingSafe, chunkingSafe ? guards : [])
        }
    }

    /// The three vocabulary ids a merge rank resolves to, plus whether its product needs a
    /// metaspace chunk guard. An id is `-1` when the token is absent from the vocabulary.
    private struct ResolvedMerge {
        var left: Int32 = -1
        var right: Int32 = -1
        var merged: Int32 = -1
        var guarded: Bool = false
    }

    /// Number of bytes of `right` that the merge product drops because they repeat the
    /// model's continuing-subword prefix.
    @inline(__always)
    private static func prefixSkip(right: UnsafeBufferPointer<UInt8>, prefix: [UInt8]) -> Int {
        guard !prefix.isEmpty, right.count >= prefix.count else { return 0 }
        for i in 0..<prefix.count where right[i] != prefix[i] { return 0 }
        return prefix.count
    }

    @inline(__always)
    private static func concatenate(
        left: UnsafeBufferPointer<UInt8>, right: UnsafeBufferPointer<UInt8>, skip: Int,
        into write: UnsafeMutablePointer<UInt8>
    ) {
        if let address = left.baseAddress, !left.isEmpty { write.update(from: address, count: left.count) }
        if skip < right.count, let address = right.baseAddress {
            (write + left.count).update(from: address + skip, count: right.count - skip)
        }
    }

    /// Merge counts from which resolving the symbols across cores pays for the hand-off.
    /// Byte-level vocabularies serialize a hundred thousand merges and more.
    private static let concurrentMergeThreshold = 32768

    /// Resolves every rank's three symbol ids before the table is filled.
    ///
    /// Each rank probes an open-addressing index and a token-byte table that together are far
    /// larger than the last-level cache, and the probes are independent of one another, so the
    /// pass is limited by memory latency rather than by work. Splitting it across cores
    /// overlaps those misses; the table itself is still filled in rank order afterwards, so
    /// the result does not depend on how the ranks were divided.
    private static func resolveMerges(
        pairs: PackedStringPairs, vocab: ModelVocabulary, prefixBytes: [UInt8], guarded: Bool,
        into resolved: UnsafeMutablePointer<ResolvedMerge>
    ) {
        let total = pairs.count
        // Several chunks per core: the ranks are split up front, and a phone's efficiency
        // cores would otherwise hold up an even split.
        let chunks = min(ProcessInfo.processInfo.activeProcessorCount, 8) * 4
        let span = (total + chunks - 1) / chunks
        pairs.utf8.withUnsafeBufferPointer { utf8 in
            pairs.offsets.withUnsafeBufferPointer { offsets in
                // Each worker writes only its own half-open range of `resolved` and reads the
                // parsed tables, which are immutable for the duration of the pass.
                nonisolated(unsafe) let utf8 = utf8
                nonisolated(unsafe) let offsets = offsets
                nonisolated(unsafe) let resolved = resolved
                DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                    let lower = chunk * span
                    let upper = min(lower + span, total)
                    guard lower < upper else { return }
                    var capacity = 256
                    var scratch = UnsafeMutablePointer<UInt8>.allocate(capacity: capacity)
                    defer { scratch.deallocate() }
                    for rank in lower..<upper {
                        let leftLow = Int(offsets[2 * rank])
                        let leftHigh = Int(offsets[2 * rank + 1])
                        let rightHigh = Int(offsets[2 * rank + 2])
                        let left = UnsafeBufferPointer(rebasing: utf8[leftLow..<leftHigh])
                        let right = UnsafeBufferPointer(rebasing: utf8[leftHigh..<rightHigh])
                        let skip = prefixSkip(right: right, prefix: prefixBytes)
                        let length = left.count + max(right.count - skip, 0)
                        if length > capacity {
                            scratch.deallocate()
                            capacity = max(length, capacity * 2)
                            scratch = .allocate(capacity: capacity)
                        }
                        concatenate(left: left, right: right, skip: skip, into: scratch)
                        let product = UnsafeBufferPointer(start: scratch, count: length)
                        resolved[rank] = ResolvedMerge(
                            left: vocab.id(of: left),
                            right: vocab.id(of: right),
                            merged: vocab.id(of: product),
                            guarded: guarded && hasInteriorMetaspace(product))
                    }
                }
            }
        }
    }

    private static func buildMergeTable(
        mergeList: [Config], vocab: ModelVocabulary, continuingPrefix: String, endSuffix: String,
        ignoreMerges: Bool
    ) throws -> (table: MergeTable, symbolCount: Int, chunking: Bool, guards: [(bytes: [UInt8], offset: Int)]) {
        var intern = MergeIntern(
            vocab: vocab, continuingPrefix: continuingPrefix, endSuffix: endSuffix, ignoreMerges: ignoreMerges,
            expectedCount: mergeList.count)
        // The serialized list uses one format throughout. Headers only belong to the
        // legacy text format and do not consume a merge rank.
        let legacy = mergeList.first?.string() != nil
        var rank = 0
        for element in mergeList {
            let a: String
            let b: String
            if legacy, let line = element.string() {
                if line.hasBytePrefix("#version") { continue }
                let parts = line.unicodeScalars.split(separator: " ", maxSplits: 2, omittingEmptySubsequences: false)
                guard parts.count == 2 else {
                    throw TokenizerError.invalidConfiguration("BPE legacy merge must contain exactly one space")
                }
                a = String(parts[0])
                b = String(parts[1])
            } else if !legacy, let pair = element.array(), pair.count == 2,
                let left = pair[0].string(), let right = pair[1].string()
            {
                a = left
                b = right
            } else {
                throw TokenizerError.invalidConfiguration("BPE merges must be all strings or all pairs of strings")
            }
            var aCopy = a
            var bCopy = b
            try aCopy.withUTF8 { leftBytes in
                try bCopy.withUTF8 { rightBytes in
                    try intern.add(left: leftBytes, right: rightBytes, rank: rank)
                }
            }
            rank += 1
        }
        return intern.finish()
    }

    private static func buildMergeTable(
        pairs: PackedStringPairs, vocab: ModelVocabulary, continuingPrefix: String, endSuffix: String,
        ignoreMerges: Bool
    ) throws -> (table: MergeTable, symbolCount: Int, chunking: Bool, guards: [(bytes: [UInt8], offset: Int)]) {
        var intern = MergeIntern(
            vocab: vocab, continuingPrefix: continuingPrefix, endSuffix: endSuffix, ignoreMerges: ignoreMerges,
            expectedCount: pairs.count)
        if pairs.count >= concurrentMergeThreshold, ProcessInfo.processInfo.activeProcessorCount > 1 {
            return try PageBuffer<ResolvedMerge>.withScratch(count: pairs.count) { resolved in
                resolveMerges(
                    pairs: pairs, vocab: vocab, prefixBytes: Array(continuingPrefix.utf8),
                    guarded: intern.chunkingSafe, into: resolved)
                for rank in 0..<pairs.count {
                    try pairs.withPair(at: rank) { left, right in
                        try intern.add(resolved: resolved[rank], left: left, right: right, rank: rank)
                    }
                }
                return intern.finish()
            }
        }
        for rank in 0..<pairs.count {
            try pairs.withPair(at: rank) { left, right in
                try intern.add(left: left, right: right, rank: rank)
            }
        }
        return intern.finish()
    }

    required convenience init(tokenizerConfig: Config, tokenizerData: Config, addedTokens: [String: Int]) throws {
        try self.init(
            tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData, addedTokens: addedTokens,
            usesByteLevelInput: false)
    }

    init(
        tokenizerConfig: Config, tokenizerData: Config, addedTokens: [String: Int], usesByteLevelInput: Bool
    ) throws {
        if !tokenizerData.model.dropout.isNull() {
            guard let dropout = tokenizerData.model.dropout.double(), dropout >= 0, dropout <= 1 else {
                throw TokenizerError.invalidConfiguration("BPE dropout must be between zero and one")
            }
            guard dropout == 0 else {
                throw TokenizerError.unsupportedComponent("BPE dropout (stochastic tokenization)")
            }
        }
        let vocab = try Vocabulary(
            vocab: tokenizerData.model.vocab, addedTokens: addedTokens, addedTokenConfig: tokenizerData.addedTokens)
        self.vocab = vocab
        let modelVocabulary = try ModelVocabulary(vocab, config: tokenizerData.model.vocab)
        self.modelVocabulary = modelVocabulary
        // Segmentation is defined by tokenizer.json, including a null/absent fallback.
        // Validate before allocating the owned symbol buffers: ordinary encode cannot throw.
        let modelUnknown = tokenizerData.model.unkToken.string()
        modelUnknownTokenId = modelUnknown.flatMap { modelVocabulary.id(of: $0) }
        continuingPrefix = tokenizerData.model.continuingSubwordPrefix.string(or: "")
        endSuffix = tokenizerData.model.endOfWordSuffix.string(or: "")
        var byteIds = [Int32](repeating: -1, count: 256)
        for b in 0..<256 {
            byteIds[b] = modelVocabulary.id(ofScalar: Unicode.Scalar(ByteLevelAlphabet.byteToScalar[b])!)
        }
        if modelUnknown != nil, modelUnknownTokenId == nil {
            // A complete ByteLevel alphabet makes the missing BPE fallback unreachable, as for
            // poolside/Laguna-XS.2, whose `[UNK]` is in neither vocabulary. An added token keeps
            // its serialized ID for the wrapper.
            guard usesByteLevelInput,
                continuingPrefix.isEmpty, endSuffix.isEmpty, !byteIds.contains(-1)
            else {
                throw TokenizerError.invalidConfiguration("BPE unknown token is absent from the model vocabulary")
            }
        }
        // GPT-2/Whisper expose an unknown special-token ID even when BPE has no fallback.
        // Keep that wrapper API without letting it alter the serialized segmentation rules.
        unknownToken = TokenizerModel.unknownToken(from: tokenizerConfig) ?? modelUnknown
        unknownTokenId = unknownToken.flatMap { vocab.id(of: $0) }
        ignoreMerges = tokenizerData.model.ignoreMerges.boolean(or: false)

        let built: (table: MergeTable, symbolCount: Int, chunking: Bool, guards: [(bytes: [UInt8], offset: Int)])
        if let packed = tokenizerData.model.merges.asPackedStringPairs() {
            built = try Self.buildMergeTable(
                pairs: packed, vocab: modelVocabulary, continuingPrefix: continuingPrefix, endSuffix: endSuffix,
                ignoreMerges: ignoreMerges)
        } else if let mergeList = tokenizerData.model.merges.array() {
            built = try Self.buildMergeTable(
                mergeList: mergeList, vocab: modelVocabulary, continuingPrefix: continuingPrefix,
                endSuffix: endSuffix, ignoreMerges: ignoreMerges)
        } else {
            throw TokenizerError.invalidConfiguration("BPE model is missing `merges`")
        }
        merges = built.table
        symbolCount = built.symbolCount
        metaspaceChunkGuards = built.guards

        byteSymbolIds = Self.owned(byteIds)

        var scalarIds = [Int32](repeating: -1, count: Int(Self.scalarTableLimit))
        for v in 0..<Self.scalarTableLimit {
            guard let scalar = Unicode.Scalar(v) else { continue }
            scalarIds[Int(v)] = modelVocabulary.id(ofScalar: scalar)
        }
        scalarSymbolIds = Self.owned(scalarIds)

        var hexa = [Int32](repeating: -1, count: 256)
        for b in 0..<256 {
            hexa[b] = Int32(modelVocabulary.id(of: Self.hexaTokenStrings[b]) ?? -1)
        }
        hexaTokenIds = Self.owned(hexa)
        // Without an unknown token or a complete byte fallback, unknown scalars are dropped
        // before merging (tokenizers' BPE::merge_word), so `▁` runs can form across them.
        let dropsUnknownScalars =
            modelUnknownTokenId == nil && !(tokenizerData.model.byteFallback.boolean(or: false) && !hexa.contains(-1))
        metaspaceChunking = built.chunking && !dropsUnknownScalars

        eosToken = addedTokenAsString(tokenizerConfig.eosToken)
        eosTokenId = eosToken.flatMap { vocab.id(of: $0) }
        bosToken = addedTokenAsString(tokenizerConfig.bosToken)
        bosTokenId = bosToken.flatMap { vocab.id(of: $0) }
        fuseUnknownTokens = tokenizerData.model.fuseUnk.boolean(or: false)
        byteFallback = tokenizerData.model.byteFallback.boolean(or: false)
    }

    /// Source bytes the token with `id` stands for, or `nil` when the ID alone does not
    /// determine it. A token normally stands for its own spelling; a `<0xNN>` byte-fallback
    /// token stands for the single byte `NN`, which is what it was looked up for.
    func sourceLength(of id: Int) -> Int? {
        guard id != modelUnknownTokenId else { return nil }
        let count = vocab.byteCount(of: id)
        guard count > 0 else { return nil }
        guard count == Self.hexaTokenLength, byteFallback, isHexaToken(id) else { return count }
        return 1
    }

    /// Source bytes the token with `id` stands for in a byte-level model, where every source
    /// byte is spelled as exactly one scalar of the byte-level alphabet.
    func byteLevelSourceLength(of id: Int) -> Int? {
        let scalars = vocab.withBytes(of: id) { spelling in
            spelling.reduce(0) { $0 + ($1 & 0xC0 == 0x80 ? 0 : 1) }
        }
        return scalars > 0 ? scalars : nil
    }

    /// Whether `id` is the `<0xNN>` token standing for a single byte.
    private func isHexaToken(_ id: Int) -> Bool {
        func digit(_ byte: UInt8) -> Int? {
            switch byte {
            case UInt8(ascii: "0")...UInt8(ascii: "9"): Int(byte - UInt8(ascii: "0"))
            case UInt8(ascii: "A")...UInt8(ascii: "F"): Int(byte - UInt8(ascii: "A")) + 10
            default: nil
            }
        }
        let byte = vocab.withBytes(of: id) { spelling -> UInt8? in
            guard spelling[0] == UInt8(ascii: "<"), spelling[1] == UInt8(ascii: "0"),
                spelling[2] == UInt8(ascii: "x"), spelling[5] == UInt8(ascii: ">"),
                let high = digit(spelling[3]), let low = digit(spelling[4])
            else { return nil }
            return UInt8(high << 4 | low)
        }
        // The vocabulary can spell a token like a byte token without it being one.
        guard let byte else { return false }
        return hexaTokenIds[Int(byte)] == Int32(id)
    }

    /// `<0x00>` … `<0xFF>`
    static let hexaTokenLength = 6
    static let hexaTokenStrings: [String] = {
        let digits = Array("0123456789ABCDEF".utf8)
        let angleOpen = UInt8(ascii: "<"), angleClose = UInt8(ascii: ">")
        return (0..<256).map { byte in
            String(
                decoding: [
                    angleOpen, UInt8(ascii: "0"), UInt8(ascii: "x"), digits[byte >> 4], digits[byte & 15],
                    angleClose,
                ], as: UTF8.self)
        }
    }()

    /// `true` if `token` has a `▁` at a non-initial position that is not preceded by `▁`.
    static func hasInteriorMetaspace(_ token: String) -> Bool {
        var copy = token
        return copy.withUTF8(hasInteriorMetaspace)
    }

    /// Byte offsets of every `▁` in `bytes` at a non-initial position not preceded by `▁`.
    static func interiorMetaspaceOffsets(_ bytes: UnsafeBufferPointer<UInt8>) -> [Int] {
        var result: [Int] = []
        var i = 1
        let n = bytes.count
        while i + 2 < n {
            if bytes[i] == 0xE2, bytes[i + 1] == 0x96, bytes[i + 2] == 0x81 {
                let precededByMetaspace = i >= 3 && bytes[i - 3] == 0xE2 && bytes[i - 2] == 0x96 && bytes[i - 1] == 0x81
                if !precededByMetaspace { result.append(i) }
                i += 3
            } else {
                i += 1
            }
        }
        return result
    }

    /// Byte-level variant: `▁` is `E2 96 81` in UTF-8.
    static func hasInteriorMetaspace(_ bytes: UnsafeBufferPointer<UInt8>) -> Bool {
        var i = 1
        let n = bytes.count
        while i + 2 < n {
            if bytes[i] == 0xE2, bytes[i + 1] == 0x96, bytes[i + 2] == 0x81 {
                let precededByMetaspace = i >= 3 && bytes[i - 3] == 0xE2 && bytes[i - 2] == 0x96 && bytes[i - 1] == 0x81
                if !precededByMetaspace { return true }
                i += 3
            } else {
                i += 1
            }
        }
        return false
    }

    // MARK: - Vocabulary access

    func convertTokenToId(_ token: String) -> Int? {
        vocab.id(of: token) ?? unknownTokenId
    }

    func convertIdToToken(_ id: Int) -> String? {
        vocab.token(id)
    }

    @inline(__always)
    func isVocabularyId(_ id: Int32) -> Bool {
        id >= 0 && Int(id) < vocab.count && vocab.contains(id: Int(id))
    }

    // MARK: - Symbol construction

    /// A BPE symbol: a token id plus the UTF-8 byte range it covers in the word.
    struct Symbol {
        var id: Int32
        var start: Int32
        var end: Int32
    }

    /// Fills `symbols` with the initial symbols of a byte-level word (one per byte).
    @inline(__always)
    func byteLevelSymbols(_ bytes: UnsafeBufferPointer<UInt8>, into symbols: inout [Symbol]) {
        symbols.removeAll(keepingCapacity: true)
        symbols.reserveCapacity(bytes.count)
        for (i, b) in bytes.enumerated() {
            symbols.append(Symbol(id: byteSymbolIds[Int(b)], start: Int32(i), end: Int32(i + 1)))
        }
    }

    /// Fills `symbols` with the initial symbols of a plain word (one per Unicode scalar).
    @inline(__always)
    func scalarSymbols(_ word: Substring, into symbols: inout [Symbol]) {
        var copy = word
        copy.withUTF8 { scalarSymbols($0, into: &symbols) }
    }

    /// Fills `symbols` with one symbol per Unicode scalar of the UTF-8 `bytes`.
    @inline(__always)
    func scalarSymbols(_ bytes: UnsafeBufferPointer<UInt8>, into symbols: inout [Symbol]) {
        symbols.removeAll(keepingCapacity: true)
        var i = 0
        let n = bytes.count
        while i < n {
            let (value, width) = UTF8Cursor.decode(bytes, at: i)
            let id: Int32
            if value < Self.scalarTableLimit {
                id = scalarSymbolIds[Int(value)]
            } else if let scalar = Unicode.Scalar(value) {
                id = modelVocabulary.id(ofScalar: scalar)
            } else {
                id = -1
            }
            symbols.append(Symbol(id: id, start: Int32(i), end: Int32(i + width)))
            i += width
        }
    }

    /// Used only for configured affixes or missing initial symbols. Resolve fallback and
    /// pending unknowns before merges, matching tokenizers' BPE::merge_word.
    func referenceSymbols(_ bytes: UnsafeBufferPointer<UInt8>, byteLevel: Bool, into symbols: inout [Symbol]) {
        symbols.removeAll(keepingCapacity: true)
        var pendingUnknown: Symbol?
        var i = 0
        while i < bytes.count {
            let value: UInt32
            let width: Int
            if byteLevel {
                value = ByteLevelAlphabet.byteToScalar[Int(bytes[i])]; width = 1
            } else {
                (value, width) = UTF8Cursor.decode(bytes, at: i)
            }
            let end = i + width
            var spelling = String(Unicode.Scalar(value)!)
            if i > 0 { spelling = continuingPrefix + spelling }
            if end == bytes.count { spelling += endSuffix }
            if let id = modelVocabulary.id(of: spelling) {
                if let pendingUnknown { symbols.append(pendingUnknown) }
                pendingUnknown = nil
                symbols.append(Symbol(id: Int32(id), start: Int32(i), end: Int32(end)))
            } else if byteFallback, spelling.utf8.allSatisfy({ hexaTokenIds[Int($0)] >= 0 }) {
                for byte in spelling.utf8 {
                    symbols.append(Symbol(id: hexaTokenIds[Int(byte)], start: Int32(i), end: Int32(end)))
                }
            } else if let modelUnknownTokenId {
                if let previous = pendingUnknown, fuseUnknownTokens {
                    pendingUnknown = Symbol(id: previous.id, start: previous.start, end: Int32(end))
                } else {
                    if let pendingUnknown { symbols.append(pendingUnknown) }
                    pendingUnknown = Symbol(id: Int32(modelUnknownTokenId), start: Int32(i), end: Int32(end))
                }
            }
            i = end
        }
        if let pendingUnknown { symbols.append(pendingUnknown) }
    }

    // MARK: - Merging

    /// Runs BPE merges over `symbols` in place, compacting the array to the surviving pieces.
    func merge(_ symbols: inout [Symbol], scratch: inout MergeScratch) {
        let n = symbols.count
        guard n >= 2 else { return }
        if n <= 96 {
            mergeLinear(&symbols, scratch: &scratch)
        } else {
            mergeHeap(&symbols, scratch: &scratch)
        }
    }

    /// Linear loop: repeatedly find the lowest-rank adjacent pair (leftmost on ties).
    func mergeLinear(_ symbols: inout [Symbol], scratch: inout MergeScratch) {
        var ranks = scratch.ranks
        defer { scratch.ranks = ranks }
        ranks.removeAll(keepingCapacity: true)

        var count = symbols.count
        // ranks[i] is the rank of merging symbols[i] with symbols[i + 1].
        for i in 0..<(count - 1) {
            ranks.append(merges.rank(left: symbols[i].id, right: symbols[i + 1].id))
        }

        while count > 1 {
            var best = UInt32.max
            var bestIndex = -1
            // Conditional selects instead of a branch: the branchy scan swung 25-30% with code placement.
            for i in 0..<(count - 1) {
                let rank = ranks[i]
                let lower = rank < best
                best = lower ? rank : best
                bestIndex = lower ? i : bestIndex
            }
            guard bestIndex >= 0 else { break }

            let i = bestIndex
            let merged = merges.lookup(left: symbols[i].id, right: symbols[i + 1].id)!.merged
            symbols[i].id = merged
            symbols[i].end = symbols[i + 1].end
            symbols.remove(at: i + 1)
            ranks.remove(at: i)
            count -= 1

            if i > 0 {
                ranks[i - 1] = merges.rank(left: symbols[i - 1].id, right: symbols[i].id)
            }
            if i < count - 1 {
                ranks[i] = merges.rank(left: symbols[i].id, right: symbols[i + 1].id)
            }
        }
    }

    fileprivate struct Candidate: Comparable {
        let rank: UInt32
        let left: Int32

        static func < (lhs: Candidate, rhs: Candidate) -> Bool {
            if lhs.rank != rhs.rank { return lhs.rank < rhs.rank }
            return lhs.left < rhs.left
        }
    }

    /// Priority-queue variant for long words (linked list + min-heap with lazy deletion).
    func mergeHeap(_ symbols: inout [Symbol], scratch: inout MergeScratch) {
        let n = symbols.count
        guard n >= 2 else { return }

        // Move the buffers out while merging: copying them out would leave a second array
        // owner in scratch and trigger copy-on-write allocations on every long word.
        var next: [Int32] = []
        var prev: [Int32] = []
        var alive: [Bool] = []
        var heap = MinHeap<Candidate>()
        swap(&next, &scratch.next)
        swap(&prev, &scratch.prev)
        swap(&alive, &scratch.alive)
        swap(&heap, &scratch.heap)
        defer {
            swap(&next, &scratch.next)
            swap(&prev, &scratch.prev)
            swap(&alive, &scratch.alive)
            swap(&heap, &scratch.heap)
        }
        if next.count < n {
            let additional = n - next.count
            next.append(contentsOf: repeatElement(-1, count: additional))
            prev.append(contentsOf: repeatElement(-1, count: additional))
            alive.append(contentsOf: repeatElement(true, count: additional))
        }
        // Keep the initialized storage at its high-water mark and reset only the active
        // prefix. Every link stays inside that prefix or terminates at -1.
        next.withUnsafeMutableBufferPointer { next in
            prev.withUnsafeMutableBufferPointer { prev in
                alive.withUnsafeMutableBufferPointer { alive in
                    for i in 0..<n {
                        prev[i] = Int32(i - 1)
                        next[i] = i == n - 1 ? -1 : Int32(i + 1)
                        alive[i] = true
                    }
                }
            }
        }

        // The previous merge drained the heap, including stale candidates.
        heap.reserveCapacity(n)

        func enqueue(_ left: Int) {
            let right = next[left]
            guard right >= 0 else { return }
            let rank = merges.rank(left: symbols[left].id, right: symbols[Int(right)].id)
            if rank != UInt32.max {
                heap.push(Candidate(rank: rank, left: Int32(left)))
            }
        }

        for i in 0..<(n - 1) { enqueue(i) }

        while let top = heap.pop() {
            let i = Int(top.left)
            guard alive[i] else { continue }
            let j = Int(next[i])
            guard j >= 0, alive[j] else { continue }
            guard let entry = merges.lookup(left: symbols[i].id, right: symbols[j].id), entry.rank == top.rank else {
                continue
            }
            symbols[i].id = entry.merged
            symbols[i].end = symbols[j].end
            let k = next[j]
            next[i] = k
            if k >= 0 { prev[Int(k)] = Int32(i) }
            alive[j] = false

            if prev[i] >= 0 { enqueue(Int(prev[i])) }
            enqueue(i)
        }

        var write = 0
        var cursor = 0
        while cursor >= 0 {
            symbols[write] = symbols[cursor]
            write += 1
            cursor = Int(next[cursor])
        }
        symbols.removeSubrange(write...)
    }

    // MARK: - Encoding

    func makeEncoder() -> PieceEncoder {
        Encoder(model: self)
    }

    /// Reusable per-call working state.
    struct MergeScratch {
        var ranks: [UInt32] = []
        // Allocated only by the long-word path and exclusively owned by this encoder.
        fileprivate var next: [Int32] = []
        fileprivate var prev: [Int32] = []
        fileprivate var alive: [Bool] = []
        fileprivate var heap = MinHeap<Candidate>()
    }

    /// Stateful encoder holding scratch buffers, pooled across `encode` calls. Each call tries
    /// to take ownership of the shared pretoken cache; if another thread holds it, encoding
    /// memoises into a private table rather than blocking.
    ///
    /// The buffers are only ever touched by the single caller holding the encoder, so dynamic
    /// exclusivity enforcement on them is pure overhead.
    final class Encoder: PieceEncoder {
        let model: BPETokenizer
        @exclusivity(unchecked) var symbols: [Symbol] = []
        @exclusivity(unchecked) var scratch = MergeScratch()
        @exclusivity(unchecked) var fallbackBytes: [UInt8] = []
        @exclusivity(unchecked) private var lease = PretokenCacheLease()

        init(model: BPETokenizer) {
            self.model = model
            symbols.reserveCapacity(64)
        }

        override func begin() { lease.begin(shared: model.cache) }

        override func finish() { lease.finish(shared: model.cache) }

        override func encode(piece: Substring, byteLevel: Bool, into ids: inout [Int]) {
            var word = piece
            word.withUTF8 { bytes in
                encode(bytes: bytes, byteLevel: byteLevel, into: &ids)
            }
        }

        override func encode(bytes: UnsafeBufferPointer<UInt8>, byteLevel: Bool, into ids: inout [Int]) {
            guard !bytes.isEmpty else { return }
            if !byteLevel, model.metaspaceChunking, bytes.count > 3 {
                encodeChunked(bytes, into: &ids)
            } else {
                encodeWord(bytes, byteLevel: byteLevel, into: &ids)
            }
        }

        /// Splits a SentencePiece word at every `▁` that starts a new word (not part of a
        /// `▁` run, and not inside a guarded merge product) and encodes the chunks
        /// independently. See ``BPETokenizer/metaspaceChunking``.
        private func encodeChunked(_ bytes: UnsafeBufferPointer<UInt8>, into ids: inout [Int]) {
            let n = bytes.count
            let guards = model.metaspaceChunkGuards
            var start = 0
            var p = 1
            while p + 2 < n {
                if bytes[p] == 0xE2, bytes[p + 1] == 0x96, bytes[p + 2] == 0x81 {
                    let precededByMetaspace =
                        p >= 3 && bytes[p - 3] == 0xE2 && bytes[p - 2] == 0x96 && bytes[p - 1] == 0x81
                    if !precededByMetaspace, !Self.isGuarded(bytes, at: p, guards: guards) {
                        encodeWord(UnsafeBufferPointer(rebasing: bytes[start..<p]), byteLevel: false, into: &ids)
                        start = p
                    }
                    p += 3
                } else {
                    p += 1
                }
            }
            encodeWord(UnsafeBufferPointer(rebasing: bytes[start..<n]), byteLevel: false, into: &ids)
        }

        /// `true` if a guarded merge product occurs in `bytes` with its interior `▁` at `p`.
        @inline(__always)
        private static func isGuarded(
            _ bytes: UnsafeBufferPointer<UInt8>, at p: Int, guards: [(bytes: [UInt8], offset: Int)]
        ) -> Bool {
            for g in guards {
                let lo = p - g.offset
                let hi = lo + g.bytes.count
                guard lo >= 0, hi <= bytes.count else { continue }
                var match = true
                for k in 0..<g.bytes.count where bytes[lo + k] != g.bytes[k] {
                    match = false
                    break
                }
                if match { return true }
            }
            return false
        }

        private func encodeWord(_ bytes: UnsafeBufferPointer<UInt8>, byteLevel: Bool, into ids: inout [Int]) {
            let cache = lease.cache
            if let cache, cache.lookup(bytes, byteLevel: byteLevel, into: &ids) {
                return
            }
            let start = ids.count
            if model.ignoreMerges {
                // `ignore_merges` (Llama 3): a word that is itself a token skips the merges.
                let id: Int32
                if byteLevel {
                    fallbackBytes.removeAll(keepingCapacity: true)
                    ByteLevelAlphabet.appendEncoded(bytes, to: &fallbackBytes)
                    id = fallbackBytes.withUnsafeBufferPointer { model.modelVocabulary.id(of: $0) }
                } else {
                    id = model.modelVocabulary.id(of: bytes)
                }
                if id >= 0 {
                    ids.append(Int(id))
                    if let cache { cache.insert(bytes, byteLevel: byteLevel, ids: ids[start...]) }
                    return
                }
            }

            if byteLevel {
                model.byteLevelSymbols(bytes, into: &symbols)
            } else {
                model.scalarSymbols(bytes, into: &symbols)
            }
            if model.hasAffixes || symbols.contains(where: { $0.id < 0 }) {
                model.referenceSymbols(bytes, byteLevel: byteLevel, into: &symbols)
            }
            model.merge(&symbols, scratch: &scratch)

            for symbol in symbols {
                if model.isVocabularyId(symbol.id) {
                    ids.append(Int(symbol.id))
                } else {
                    appendFallback(bytes: bytes, symbol: symbol, byteLevel: byteLevel, into: &ids)
                }
            }

            if let cache {
                cache.insert(bytes, byteLevel: byteLevel, ids: ids[start...])
            }
        }

        /// Byte-fallback for a piece that is not a vocabulary token.
        private func appendFallback(
            bytes: UnsafeBufferPointer<UInt8>, symbol: Symbol, byteLevel: Bool, into ids: inout [Int]
        ) {
            if !model.byteFallback {
                if let unknown = model.modelUnknownTokenId { ids.append(unknown) }
                return
            }
            let slice = UnsafeBufferPointer(rebasing: bytes[Int(symbol.start)..<Int(symbol.end)])
            fallbackBytes.removeAll(keepingCapacity: true)
            if byteLevel {
                // The reference implementation hex-encodes the *alphabet* string of the piece.
                ByteLevelAlphabet.appendEncoded(slice, to: &fallbackBytes)
            } else {
                fallbackBytes.append(contentsOf: slice)
            }
            for b in fallbackBytes {
                let id = model.hexaTokenIds[Int(b)]
                if id >= 0 {
                    ids.append(Int(id))
                } else if let unk = model.modelUnknownTokenId {
                    ids.append(unk)
                }
            }
        }
    }

    // MARK: - String API (compatibility)

    /// Tokenizes an already pre-tokenized (alphabet-encoded) chunk into token strings.
    func tokenize(text: String) -> [String] {
        let encoder = makeEncoder()
        encoder.begin()
        defer { encoder.finish() }
        var ids: [Int] = []
        encoder.encode(piece: Substring(text), byteLevel: false, into: &ids)
        return ids.compactMap { vocab.token($0) }
    }

    /// Applies BPE merges to `token` and returns the resulting pieces (no fallback handling).
    func bpe(token: String) -> [String] {
        var symbols: [Symbol] = []
        var scratch = MergeScratch()
        scalarSymbols(Substring(token), into: &symbols)
        guard !symbols.isEmpty else { return [] }
        merge(&symbols, scratch: &scratch)
        var copy = token
        return copy.withUTF8 { bytes in
            symbols.map { symbol in
                String(
                    decoding: UnsafeBufferPointer(rebasing: bytes[Int(symbol.start)..<Int(symbol.end)]), as: UTF8.self)
            }
        }
    }

    /// Splits with the GPT-2 regex and maps every byte to the byte-level alphabet.
    func byteEncode(text: String) -> [String] {
        var pieces: [Substring] = []
        KnownSplitPattern.gpt2.split(Substring(text), into: &pieces)
        return pieces.map { ByteLevelAlphabet.encode($0.utf8) }
    }

    /// Splits with the GPT-2 regex and returns `<0xNN>` tokens for every byte.
    func hexaEncode(text: String) -> [String] {
        var result: [String] = []
        for b in text.utf8 {
            result.append(Self.hexaTokenStrings[Int(b)])
        }
        return result
    }
}

// MARK: - Min-heap

struct MinHeap<Element: Comparable> {
    private var storage: [Element] = []

    var isEmpty: Bool { storage.isEmpty }

    mutating func reserveCapacity(_ n: Int) {
        storage.reserveCapacity(n)
    }

    mutating func push(_ element: Element) {
        storage.append(element)
        var i = storage.count - 1
        while i > 0 {
            let parent = (i - 1) / 2
            if storage[parent] <= storage[i] { break }
            storage.swapAt(parent, i)
            i = parent
        }
    }

    mutating func pop() -> Element? {
        guard !storage.isEmpty else { return nil }
        let top = storage[0]
        let last = storage.removeLast()
        if storage.isEmpty { return top }
        storage[0] = last
        var i = 0
        let n = storage.count
        while true {
            let l = 2 * i + 1
            let r = 2 * i + 2
            var smallest = i
            if l < n, storage[l] < storage[smallest] { smallest = l }
            if r < n, storage[r] < storage[smallest] { smallest = r }
            if smallest == i { break }
            storage.swapAt(i, smallest)
            i = smallest
        }
        return top
    }
}
