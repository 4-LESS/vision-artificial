package com.robotvision.vision

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class DepthModelProfile(
    val id: String,
    val file: String,
    val absolutePath: String,
    val inputWidth: Int,
    val inputHeight: Int,
    val norm: String,
    val threads: Int,
    val ortFallbackThreads: Int,
    val ep: String,
    val remoteHost: String = "127.0.0.1",
    val remotePort: Int = 5005,
    val remoteTimeoutMs: Int = 200,
    val remoteDetection: Boolean = false,
    val fallbackLocalPath: String = ""
)

class ModelRegistry(private val context: Context) {
    fun getExternalModelsDir(): File {
        val ext = context.getExternalFilesDir("models")
        if (ext != null && (ext.exists() || ext.mkdirs()) && ext.canWrite()) {
            return ext
        }
        val fallback = File(context.filesDir, "models")
        if (!fallback.exists()) fallback.mkdirs()
        return fallback
    }

    fun loadManifest(): List<DepthModelProfile> {
        val dir = getExternalModelsDir()
        val manifestFile = File(dir, "models_manifest.json")
        if (!manifestFile.exists()) seedDefaults(dir, manifestFile)
        if (!manifestFile.exists()) return emptyList()

        val root = JSONObject(manifestFile.readText())
        val arr = root.optJSONArray("models") ?: return emptyList()
        val idToFile = HashMap<String, String>()
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            val f = obj.optString("file", "")
            if (f.isNotEmpty()) idToFile[obj.getString("id")] = f
        }

        val list = ArrayList<DepthModelProfile>()
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            val ep = obj.optString("ep", "xnnpack")
            val fileName = obj.optString("file", "")
            val modelFile = if (fileName.isNotEmpty()) File(dir, fileName) else null
            if (ep == "remote" || (modelFile != null && modelFile.exists())) {
                val (w, h) = parseInputSize(obj.opt("input_size"))
                val fbId = obj.optString("fallback_model", "")
                val fbFile = idToFile[fbId]?.let { File(dir, it) }
                val fbPath = if (fbFile != null && fbFile.exists()) fbFile.absolutePath else ""
                list.add(
                    DepthModelProfile(
                        id = obj.getString("id"),
                        file = fileName,
                        absolutePath = modelFile?.absolutePath ?: "",
                        inputWidth = w,
                        inputHeight = h,
                        norm = obj.optString("norm", "imagenet"),
                        threads = obj.optInt("threads", 4),
                        ortFallbackThreads = obj.optInt("ort_fallback_threads", 1),
                        ep = ep,
                        remoteHost = obj.optString("host", "127.0.0.1"),
                        remotePort = obj.optInt("port", 5005),
                        remoteTimeoutMs = obj.optInt("timeout_ms", 200),
                        remoteDetection = obj.optBoolean("remote_detection", false),
                        fallbackLocalPath = fbPath
                    )
                )
            }
        }
        return list
    }

    private fun parseInputSize(raw: Any?): Pair<Int, Int> {
        if (raw is JSONArray && raw.length() >= 2) {
            return Pair(raw.optInt(0, 224), raw.optInt(1, 168))
        }
        val sq = (raw as? Number)?.toInt() ?: 224
        return Pair(sq, sq)
    }

    private fun seedDefaults(dir: File, manifestFile: File) {
        runCatching {
            context.assets.open("config/models_manifest.json").use { inp ->
                manifestFile.outputStream().use { out -> inp.copyTo(out) }
            }
        }
    }
}
