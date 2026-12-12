package com.freedomfighter.readers.speech.whisper

import com.freedomfighter.readers.speech.share.Cpu
import java.io.File

/** The JNI surface of the vendored whisper.cpp. One transcription at a time (the context is not thread-safe). */
object WhisperLib {
    init { Cpu.load("whisper") }
    @JvmStatic external fun initContext(modelPath: String): Long
    @JvmStatic external fun freeContext(ptr: Long)
    @JvmStatic external fun fullTranscribe(ptr: Long, threads: Int, language: String?, prompt: String?, vadModel: String?, vadPadMs: Int, audio: FloatArray): Int
    @JvmStatic external fun cancel()
    @JvmStatic external fun progress(): Int
    @JvmStatic external fun segmentCount(ptr: Long): Int
    @JvmStatic external fun segmentText(ptr: Long, i: Int): String
    @JvmStatic external fun segmentT0(ptr: Long, i: Int): Long
    @JvmStatic external fun segmentT1(ptr: Long, i: Int): Long
    @JvmStatic external fun detectedLanguage(ptr: Long): String
    @JvmStatic external fun systemInfo(): String
    @JvmStatic external fun languageCount(): Int
    @JvmStatic external fun languageCode(id: Int): String
    @JvmStatic external fun languageProbs(ptr: Long, threads: Int, audio: FloatArray): FloatArray?
    @JvmStatic external fun speechShare(vadModel: String, threads: Int, audio: FloatArray): Float
}

/** One line whisper heard; `newVoice` when another person starts speaking here (see [Voices]). */
data class Segment(val startMs: Long, val endMs: Long, val text: String, val newVoice: Boolean = false)

/** Threads: the big cores only, at least two. */
fun preferredThreads(): Int = runCatching {
    val freqs = (0 until Runtime.getRuntime().availableProcessors()).map { i ->
        File("/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq").readText().trim().toInt()
    }
    val min = freqs.min()
    freqs.count { it > min }.takeIf { it >= 2 } ?: (freqs.size - 2).coerceAtLeast(2)
}.getOrDefault((Runtime.getRuntime().availableProcessors() - 2).coerceAtLeast(2))

/** Run whisper over 16 kHz mono PCM; null when cancelled. */
fun transcribe(modelPath: String, pcm16k: FloatArray, language: String?, prompt: String? = null, vadModelPath: String? = null): Pair<List<Segment>, String>? {
    val ptr = WhisperLib.initContext(modelPath)
    require(ptr != 0L) { "cannot load $modelPath" }
    try {
        val rc = WhisperLib.fullTranscribe(ptr, preferredThreads(), language, prompt, vadModelPath, Vad.PAD_MS, pcm16k)
        if (rc == 1) return null
        require(rc == 0) { "whisper failed" }
        val n = WhisperLib.segmentCount(ptr)
        val segs = (0 until n).map { Segment(WhisperLib.segmentT0(ptr, it) * 10, WhisperLib.segmentT1(ptr, it) * 10, WhisperLib.segmentText(ptr, it).trim()) }
        return segs to WhisperLib.detectedLanguage(ptr)
    } finally { WhisperLib.freeContext(ptr) }
}


/**
 * A model loaded once and used for every piece of a long recording. One piece at a time. The
 * path may be `/proc/self/fd/N` when the model belongs to the sibling app (see ModelFiles).
 *
 * With [vadModelPath] the silence is never decoded: see [Vad] for what that is worth. With
 * [voices], each line is marked when another person starts speaking, while the piece of sound
 * is still at hand: see [Voices].
 */
class WhisperSession(modelPath: String, private val vadModelPath: String? = null, private val voices: Voices? = null) : AutoCloseable {
    private val ptr = WhisperLib.initContext(modelPath).also {
        if (it == 0L) {
            runCatching { voices?.close() }
            throw IllegalArgumentException("cannot load $modelPath")
        }
    }

    /** Segments with times inside the piece; null when cancelled. [onProgress] gets 0–100 while it runs. */
    fun run(pcm16k: FloatArray, language: String?, prompt: String?, onProgress: (Int) -> Unit): List<Segment>? =
        run(pcm16k, language, prompt, { false }, onProgress)

    /** Segments with times inside the piece; null when cancelled. Re-asserts [cancelled] while native code runs. */
    fun run(
        pcm16k: FloatArray,
        language: String?,
        prompt: String?,
        cancelled: () -> Boolean,
        onProgress: (Int) -> Unit,
    ): List<Segment>? {
        if (cancelled()) return null
        val done = java.util.concurrent.atomic.AtomicBoolean(false)
        val poll = Thread {
            while (!done.get()) {
                if (cancelled()) WhisperLib.cancel()
                onProgress(WhisperLib.progress())
                try { Thread.sleep(500) } catch (_: InterruptedException) { break }
            }
        }.apply { isDaemon = true; start() }
        try {
            val rc = WhisperLib.fullTranscribe(ptr, preferredThreads(), language, prompt, vadModelPath, Vad.PAD_MS, pcm16k)
            if (rc == 1 || cancelled()) return null
            require(rc == 0) { "whisper failed" }
            val n = WhisperLib.segmentCount(ptr)
            val segs = (0 until n).map { Segment(WhisperLib.segmentT0(ptr, it) * 10, WhisperLib.segmentT1(ptr, it) * 10, WhisperLib.segmentText(ptr, it).trim()) }
            return voices?.let { v -> runCatching { v.mark(pcm16k, segs) }.getOrDefault(segs) } ?: segs
        } finally { done.set(true); poll.interrupt() }
    }

    /** How likely each language is in the first thirty seconds of [pcm16k] (code → 0–1); empty on failure. */
    fun languageProbs(pcm16k: FloatArray): Map<String, Float> {
        val p = WhisperLib.languageProbs(ptr, preferredThreads(), pcm16k) ?: return emptyMap()
        return p.indices.associate { WhisperLib.languageCode(it) to p[it] }.filterKeys { it.isNotEmpty() }
    }

    /** The share of [pcm16k] that is speech (0–1); null when the detector cannot be had. */
    fun speechShare(pcm16k: FloatArray): Float? =
        vadModelPath?.let { WhisperLib.speechShare(it, preferredThreads(), pcm16k) }?.takeIf { it >= 0f }

    /** The language whisper found in the last piece (useful when it was left to detection). */
    fun language(): String = WhisperLib.detectedLanguage(ptr)

    override fun close() {
        try { WhisperLib.freeContext(ptr) } finally { voices?.close() }
    }
}
