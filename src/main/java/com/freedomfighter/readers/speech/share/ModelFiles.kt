package com.freedomfighter.readers.speech.share

import android.content.Context
import android.net.Uri
import android.os.ParcelFileDescriptor
import java.io.Closeable
import java.io.File

/**
 * A model file open for whisper or llama: our own copy on disk, or a sibling app's copy handed
 * over as a file descriptor. `/proc/self/fd/N` is a path both libraries read like any other
 * (llama maps it, whisper streams it), so nothing is copied and the two gigabytes exist once.
 * Keep it open for as long as the model is in use.
 */
class ModelHandle(val path: String, private val pfd: ParcelFileDescriptor?) : Closeable {
    /** True when the file belongs to the other app. */
    val shared: Boolean get() = pfd != null
    override fun close() { pfd?.close() }
}

/**
 * Where the models live, and how one app finds a model the other already downloaded.
 *
 * Both apps keep theirs in `files/models`; each exposes that folder read-only through
 * [ModelProvider] to apps signed with the same key. Before downloading, an app asks its sibling.
 */
object ModelFiles {
    /** The apps that share models, by package name. */
    val SIBLINGS = listOf(
        "com.freedomfighter.readersaudio",
        "com.freedomfighter.readersrecorder",
        "com.freedomfighter.readerspodcasts",
        "com.freedomfighter.readersnotes",
        "com.freedomfighter.readersphone",
        "com.freedomfighter.readersvideoeditor",
        "com.freedomfighter.readersdharma",
    )

    const val MIRROR_GITHUB_BASE = "https://github.com/funkypitt/readers-speech/releases/download/models-v1"
    const val MIRROR_DOMAIN_BASE = "https://gallaz.ch/models"

    private val MAGIC_GGML = byteArrayOf(0x6C, 0x6D, 0x67, 0x67) // "lmgg" (little-endian 0x67676d6c)
    private val MAGIC_GGUF = byteArrayOf(0x47, 0x47, 0x55, 0x46) // "GGUF"

    /**
     * Identifies which canonical model file a user-picked `.bin` or `.gguf` belongs to by checking
     * its 4-byte binary magic signature and byte size (even if Android renamed it `… (1).bin`).
     */
    fun identifyMagicAndSlot(header: ByteArray, sizeBytes: Long, fileNameHint: String? = null): String? {
        if (header.size < 4) return null
        val isGgml = (0..3).all { header[it] == MAGIC_GGML[it] }
        val isGguf = (0..3).all { header[it] == MAGIC_GGUF[it] }
        val hint = fileNameHint?.lowercase().orEmpty()
        return when {
            isGgml -> when {
                sizeBytes in 160_000_000L..350_000_000L -> "ggml-small-q5_1.bin"
                sizeBytes in 450_000_000L..950_000_000L -> "ggml-large-v3-turbo-q5_0.bin"
                else -> null
            }
            isGguf -> when {
                "gemma" in hint && sizeBytes in 2_000_000_000L..3_400_000_000L -> "gemma-3-4b-it-Q4_K_M.gguf"
                "qwen" in hint && sizeBytes in 1_500_000_000L..2_400_000_000L -> "qwen2.5-3b-instruct-q4_k_m.gguf"
                sizeBytes in 1_500_000_000L..2_280_000_000L -> "qwen2.5-3b-instruct-q4_k_m.gguf"
                sizeBytes in 2_280_000_001L..3_400_000_000L -> "gemma-3-4b-it-Q4_K_M.gguf"
                else -> null
            }
            else -> null
        }
    }

    /**
     * Copies a user-selected `.bin` or `.gguf` [sourceUri] into `files/models/<canonicalName>` after
     * verifying its binary magic header and size. Returns the imported canonical filename, or `null`
     * if the file is not a valid supported Whisper / Qwen / Gemma model.
     */
    fun importLocalUri(ctx: Context, sourceUri: Uri, fileNameHint: String? = null): String? {
        val folder = dir(ctx)
        val tmp = File(folder, "import_${System.currentTimeMillis()}.tmp")
        return try {
            val header = ByteArray(4)
            var headerLen = 0
            var total = 0L
            val input = ctx.contentResolver.openInputStream(sourceUri) ?: return null
            input.use { ins ->
                tmp.outputStream().use { out ->
                    val buf = ByteArray(512 * 1024)
                    while (true) {
                        val n = ins.read(buf)
                        if (n < 0) break
                        if (headerLen < 4) {
                            val take = minOf(4 - headerLen, n)
                            System.arraycopy(buf, 0, header, headerLen, take)
                            headerLen += take
                            if (headerLen == 4) {
                                val okMagic = (0..3).all { header[it] == MAGIC_GGML[it] } ||
                                    (0..3).all { header[it] == MAGIC_GGUF[it] }
                                if (!okMagic) return null
                            }
                        }
                        out.write(buf, 0, n)
                        total += n
                    }
                    out.flush()
                    runCatching { out.fd.sync() }
                }
            }
            val slot = identifyMagicAndSlot(header.copyOf(headerLen), total, fileNameHint) ?: return null
            val dst = own(ctx, slot)
            dst.delete()
            if (!tmp.renameTo(dst)) return null
            File(folder, "$slot.part").delete()
            refresh()
            slot
        } catch (_: Exception) {
            null
        } finally {
            if (tmp.exists()) tmp.delete()
        }
    }

    fun siblingDisplayName(ctx: Context, pkg: String): String {
        val fromPm = runCatching {
            val info = ctx.packageManager.getApplicationInfo(pkg, 0)
            ctx.packageManager.getApplicationLabel(info).toString().takeIf { it.isNotBlank() }
        }.getOrNull()
        if (fromPm != null) return fromPm
        return when {
            pkg.endsWith("readersrecorder") -> "Reader's Recorder"
            pkg.endsWith("readerspodcasts") -> "Reader's Podcasts"
            pkg.endsWith("readersaudio") -> "Reader's Audio Player"
            pkg.endsWith("readersnotes") -> "Reader's Notes"
            pkg.endsWith("readersphone") -> "Reader's Phone"
            pkg.endsWith("readersvideoeditor") -> "Reader's Video Editor"
            pkg.endsWith("readersdharma") -> "Reader's Dharma"
            else -> pkg.substringAfterLast('.')
        }
    }

    fun dir(ctx: Context): File = File(ctx.filesDir, "models").apply { mkdirs() }
    fun own(ctx: Context, name: String): File = File(dir(ctx), name)

    /** [name] readable here, or from a sibling; null when nobody has it. */
    fun open(ctx: Context, name: String, minBytes: Long): ModelHandle? {
        own(ctx, name).let { if (it.isFile && it.length() >= minBytes) return ModelHandle(it.absolutePath, null) }
        for (pkg in SIBLINGS) {
            if (pkg == ctx.packageName) continue
            val pfd = runCatching { ctx.contentResolver.openFileDescriptor(uri(pkg, name), "r") }.getOrNull() ?: continue
            if (pfd.statSize >= minBytes) return ModelHandle("/proc/self/fd/${pfd.fd}", pfd)
            pfd.close()
        }
        return null
    }

    /** Whether [name] can be read at all, here or from a sibling. Remembered a few seconds: the screens ask often. */
    fun available(ctx: Context, name: String, minBytes: Long): Boolean = holder(ctx, name, minBytes) != null

    /** The package that holds [name]: ours, a sibling's, or null. */
    fun holder(ctx: Context, name: String, minBytes: Long): String? {
        own(ctx, name).let { if (it.isFile && it.length() >= minBytes) return ctx.packageName }
        val now = System.currentTimeMillis()
        synchronized(cache) {
            cache[name]?.let { (at, who) -> if (now - at < CACHE_MS) return who }
        }
        val who = SIBLINGS.firstOrNull { pkg ->
            pkg != ctx.packageName && runCatching {
                ctx.contentResolver.openFileDescriptor(uri(pkg, name), "r")?.use { it.statSize >= minBytes } == true
            }.getOrDefault(false)
        }
        synchronized(cache) { cache[name] = now to who }
        return who
    }

    /** Forget what the siblings answered: after a download, or a deletion. */
    fun refresh() = synchronized(cache) { cache.clear() }

    private fun uri(pkg: String, name: String): Uri = Uri.parse("content://$pkg.models/$name")
    private val cache = HashMap<String, Pair<Long, String?>>()
    private const val CACHE_MS = 5_000L
}
