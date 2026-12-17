package com.robotvision.vision

import android.content.Context
import java.io.File

class NativeVisionEngine {
    companion object {
        init {
            System.loadLibrary("robot_vision_jni")
        }
    }

    @Volatile
    private var activeModelId: String = "default"

    fun initFromAssets(context: Context): Boolean {
        val yolo = copyAsset(context, "models/yolo_person.onnx")
        val depth = copyAsset(context, "models/depth_anything_v2_vits_fp16.onnx")
        val intrinsics = copyAsset(context, "config/camera_intrinsics.json")
        val config = copyAsset(context, "config/pipeline_config.json")
        return nativeInit(yolo, depth, intrinsics, config)
    }

    fun processFrame(
        nv21: ByteArray, width: Int, height: Int, timestampMs: Long,
        wantDepthVis: Boolean, tapUNorm: Float, tapVNorm: Float
    ): VisionResult? {
        val raw = nativeProcessFrame(nv21, width, height, timestampMs, wantDepthVis, tapUNorm, tapVNorm) ?: return null
        if (raw.size < 7) return null

        val state = CalibrationState.fromCode(raw[0].toInt())
        val scale = raw[1]
        val inferMs = raw[2]
        val numPersons = raw[3].toInt()
        val numArucos = raw[4].toInt()
        val tapZ = raw[5]
        val depthMs = raw[6]

        var idx = 7
        val persons = ArrayList<PersonBox>(numPersons)
        for (i in 0 until numPersons) {
            persons.add(PersonBox(raw[idx], raw[idx + 1], raw[idx + 2], raw[idx + 3], raw[idx + 4], raw[idx + 5]))
            idx += 6
        }
        val arucos = ArrayList<ArucoMarker>(numArucos)
        for (i in 0 until numArucos) {
            val id = raw[idx].toInt()
            val corners = raw.sliceArray((idx + 1)..(idx + 8))
            val zReal = raw[idx + 9]
            arucos.add(ArucoMarker(id, corners, zReal))
            idx += 10
        }
        return VisionResult(state, scale, inferMs, depthMs, activeModelId, tapZ, persons, arucos)
    }

    fun reloadDepthModel(profile: DepthModelProfile): Boolean {
        val ok = nativeReloadDepthModel(
            profile.id, profile.absolutePath, profile.inputSize, profile.norm, profile.threads, profile.ep
        )
        if (ok) activeModelId = profile.id
        return ok
    }

    fun copyDepthRgba(outRgba: ByteArray): Boolean = nativeCopyDepthRgba(outRgba)

    private fun copyAsset(context: Context, assetPath: String): String {
        val outFile = File(context.filesDir, assetPath)
        outFile.parentFile?.mkdirs()
        if (!outFile.exists()) {
            context.assets.open(assetPath).use { input ->
                outFile.outputStream().use { output -> input.copyTo(output) }
            }
        }
        return outFile.absolutePath
    }

    private external fun nativeInit(yoloPath: String, depthPath: String, intrinsicsPath: String, configPath: String): Boolean
    private external fun nativeProcessFrame(
        nv21Data: ByteArray, width: Int, height: Int, timestampMs: Long,
        wantDepthVis: Boolean, tapUNorm: Float, tapVNorm: Float
    ): FloatArray?
    private external fun nativeCopyDepthRgba(outRgba: ByteArray): Boolean
    private external fun nativeReloadDepthModel(
        id: String, modelPath: String, inputSize: Int, normType: String, numThreads: Int, ep: String
    ): Boolean
}
