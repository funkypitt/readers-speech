package com.freedomfighter.readers.speech.share

import com.freedomfighter.readers.speech.whisper.Models
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.ServerSocket
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger

class DownloadTest {
    private fun serve(payload: ByteArray, requests: AtomicInteger): Pair<ServerSocket, Thread> {
        val ss = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        val t = Thread {
            while (!ss.isClosed) {
                val sock = try { ss.accept() } catch (_: Exception) { break }
                sock.use { s ->
                    requests.incrementAndGet()
                    val r = BufferedReader(InputStreamReader(s.getInputStream(), Charsets.US_ASCII))
                    var range: String? = null
                    while (true) {
                        val line = r.readLine() ?: break
                        if (line.isEmpty()) break
                        if (line.startsWith("Range:", ignoreCase = true)) range = line.substringAfter(':').trim()
                    }
                    val out = s.getOutputStream()
                    val start = range?.removePrefix("bytes=")?.removeSuffix("-")?.toIntOrNull()
                    if (start != null && start >= payload.size) {
                        val head = "HTTP/1.1 416 Range Not Satisfiable\r\n" +
                            "Content-Range: bytes */${payload.size}\r\n" +
                            "Content-Length: 0\r\nConnection: close\r\n\r\n"
                        out.write(head.toByteArray(Charsets.US_ASCII))
                    } else if (start != null && start > 0) {
                        val rem = payload.size - start
                        val head = "HTTP/1.1 206 Partial Content\r\n" +
                            "Content-Range: bytes $start-${payload.size - 1}/${payload.size}\r\n" +
                            "Content-Length: $rem\r\nConnection: close\r\n\r\n"
                        out.write(head.toByteArray(Charsets.US_ASCII))
                        out.write(payload, start, rem)
                    } else {
                        val head = "HTTP/1.1 200 OK\r\n" +
                            "Content-Length: ${payload.size}\r\nConnection: close\r\n\r\n"
                        out.write(head.toByteArray(Charsets.US_ASCII))
                        out.write(payload)
                    }
                    out.flush()
                }
            }
        }.apply { isDaemon = true; start() }
        return ss to t
    }

    @Test fun recoversFrom416WhenPartAlreadyComplete() {
        val payload = ByteArray(4096) { (it * 31).toByte() }
        val requests = AtomicInteger(0)
        val (ss, _) = serve(payload, requests)
        val dir = Files.createTempDirectory("dl416-done").toFile()
        try {
            val target = java.io.File(dir, "model.bin")
            val part = java.io.File(dir, "model.bin.part")
            part.writeBytes(payload)
            Download.fetch("http://127.0.0.1:${ss.localPort}/model.bin", target, {}, { false })
            assertEquals(1, requests.get())
            assertFalse(part.exists())
            assertTrue(target.isFile)
            assertArrayEquals(payload, target.readBytes())
        } finally {
            ss.close()
            dir.deleteRecursively()
        }
    }

    @Test fun restartsCleanlyFrom416WhenPartIsStale() {
        val payload = ByteArray(2048) { (it * 7).toByte() }
        val requests = AtomicInteger(0)
        val (ss, _) = serve(payload, requests)
        val dir = Files.createTempDirectory("dl416-stale").toFile()
        try {
            val target = java.io.File(dir, "model.bin")
            val part = java.io.File(dir, "model.bin.part")
            part.writeBytes(ByteArray(3000) { 1 })
            Download.fetch("http://127.0.0.1:${ss.localPort}/model.bin", target, {}, { false })
            assertEquals(2, requests.get())
            assertFalse(part.exists())
            assertArrayEquals(payload, target.readBytes())
        } finally {
            ss.close()
            dir.deleteRecursively()
        }
    }

    @Test fun modelMinBytesRejectsTruncatedFiles() {
        assertTrue(Models.minBytes(Models.NORMAL) in 150_000_000L..190_000_000L)
        assertTrue(Models.minBytes(Models.HIGH) in 500_000_000L..574_000_000L)
        assertEquals(3, Models.NORMAL.urls.size)
        assertTrue(Models.HIGH.urls[1].contains("github.com/funkypitt/readers-speech/releases/download/models-v1/ggml-large-v3-turbo-q5_0.bin"))
        assertTrue(Models.HIGH.urls[2].contains("gallaz.ch/models/ggml-large-v3-turbo-q5_0.bin"))
        assertTrue("com.freedomfighter.readersdharma" in ModelFiles.SIBLINGS)
    }

    @Test fun fetchAnyFallsBackAcross404AndFollows302Redirect() {
        val payload = ByteArray(2048) { (it * 13).toByte() }
        val mirrorRequests = AtomicInteger(0)
        val (mirrorSs, _) = serve(payload, mirrorRequests)

        val deadSs = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        Thread {
            while (!deadSs.isClosed) {
                val sock = try { deadSs.accept() } catch (_: Exception) { break }
                sock.use { s ->
                    val r = BufferedReader(InputStreamReader(s.getInputStream(), Charsets.US_ASCII))
                    while (true) { if ((r.readLine() ?: "").isEmpty()) break }
                    s.getOutputStream().write("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".toByteArray())
                }
            }
        }.apply { isDaemon = true; start() }

        val redirectSs = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        Thread {
            while (!redirectSs.isClosed) {
                val sock = try { redirectSs.accept() } catch (_: Exception) { break }
                sock.use { s ->
                    val r = BufferedReader(InputStreamReader(s.getInputStream(), Charsets.US_ASCII))
                    while (true) { if ((r.readLine() ?: "").isEmpty()) break }
                    val loc = "http://127.0.0.1:${mirrorSs.localPort}/model.bin"
                    s.getOutputStream().write("HTTP/1.1 302 Found\r\nLocation: $loc\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".toByteArray())
                }
            }
        }.apply { isDaemon = true; start() }

        val dir = Files.createTempDirectory("dl-fallback").toFile()
        try {
            val target = java.io.File(dir, "model.bin")
            Download.fetchAny(
                listOf(
                    "http://127.0.0.1:${deadSs.localPort}/dead.bin",
                    "http://127.0.0.1:${redirectSs.localPort}/redirect.bin",
                ),
                target,
                {},
                { false },
            )
            assertEquals(1, mirrorRequests.get())
            assertTrue(target.isFile)
            assertArrayEquals(payload, target.readBytes())
        } finally {
            deadSs.close()
            redirectSs.close()
            mirrorSs.close()
            dir.deleteRecursively()
        }
    }

    @Test fun identifyMagicAndSlotRecognisesWhisperAndGgufModelsAndRejectsNoise() {
        val ggml = "lmgg".toByteArray(Charsets.US_ASCII)
        val gguf = "GGUF".toByteArray(Charsets.US_ASCII)
        assertEquals("ggml-small-q5_1.bin", ModelFiles.identifyMagicAndSlot(ggml, 190_000_000L, "ggml-small-q5_1 (1).bin"))
        assertEquals("ggml-large-v3-turbo-q5_0.bin", ModelFiles.identifyMagicAndSlot(ggml, 574_000_000L, "whisper.bin"))
        assertEquals("qwen2.5-3b-instruct-q4_k_m.gguf", ModelFiles.identifyMagicAndSlot(gguf, 2_105_000_000L, "qwen.gguf"))
        assertEquals("gemma-3-4b-it-Q4_K_M.gguf", ModelFiles.identifyMagicAndSlot(gguf, 2_490_000_000L, "gemma.gguf"))
        assertEquals(null, ModelFiles.identifyMagicAndSlot("<!DO".toByteArray(), 190_000_000L))
        assertEquals(null, ModelFiles.identifyMagicAndSlot(ggml, 50_000L))
    }
}
