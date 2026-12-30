import Foundation
import zlib

/// RFC 1952 gzip compressor backed by the system `zlib` library (zero third-party dependencies).
public enum GzipCompressor {
    public enum CompressionError: Error, Equatable, Sendable {
        case initFailed(Int32)
        case deflateFailed(Int32)
    }

    /// Compresses `data` into standard gzip format (`.gz`), suitable for `Content-Type: application/gzip`.
    public static func compress(_ data: Data, level: Int32 = Z_DEFAULT_COMPRESSION) throws -> Data {
        guard !data.isEmpty else { return Data() }

        var stream = z_stream()
        // windowBits = MAX_WBITS + 16 writes standard RFC 1952 gzip header and CRC32 trailer.
        let initStatus = deflateInit2_(
            &stream,
            level,
            Z_DEFLATED,
            MAX_WBITS + 16,
            MAX_MEM_LEVEL,
            Z_DEFAULT_STRATEGY,
            ZLIB_VERSION,
            Int32(MemoryLayout<z_stream>.size)
        )
        guard initStatus == Z_OK else { throw CompressionError.initFailed(initStatus) }
        defer { deflateEnd(&stream) }

        var output = Data()
        let chunkSize = 65_536
        var chunk = [UInt8](repeating: 0, count: chunkSize)

        try data.withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.bindMemory(to: Bytef.self).baseAddress else { return }
            stream.next_in = UnsafeMutablePointer(mutating: base)
            stream.avail_in = uInt(data.count)

            while true {
                let status: Int32 = chunk.withUnsafeMutableBytes { outBuf in
                    stream.next_out = outBuf.bindMemory(to: Bytef.self).baseAddress
                    stream.avail_out = uInt(chunkSize)
                    return deflate(&stream, Z_FINISH)
                }
                let produced = chunkSize - Int(stream.avail_out)
                if produced > 0 {
                    output.append(contentsOf: chunk[0..<produced])
                }
                if status == Z_STREAM_END {
                    break
                }
                if status != Z_OK && status != Z_BUF_ERROR {
                    throw CompressionError.deflateFailed(status)
                }
            }
        }

        return output
    }
}
