package com.robotvision.vision

import android.content.Context
import androidx.camera.core.ImageProxy
import java.io.File
import java.nio.ByteBuffer

class NativeVisionEngine {
    companion object {
        init {
            System.loadLibrary("robot_vision_jni")
        }
    }

    @Volatile
    private var activeModelId: String = "default"

    fun initFromAssets(context: Context): Boolean {
        val yolo = copyAsset(context, "models/yolo_person.onnx", overwrite = false)
        val depth = copyAsset(context, "models/depth_anything_v2_vits_fp16.onnx", overwrite = false)
        val intrinsics = resolveConfig(context, "camera_intrinsics.json")
        val config = resolveConfig(context, "pipeline_config.json")
        return nativeInit(yolo, depth, intrinsics, config)
    }

    private fun resolveConfig(context: Context, fileName: String): String {
        val extDir = context.getExternalFilesDir("config")
        if (extDir != null) {
            val extFile = File(extDir, fileName)
            if (extFile.exists()) return extFile.absolutePath
        }
        return copyAsset(context, "config/$fileName", overwrite = true)
    }

    fun processFrame(
        image: ImageProxy, timestampMs: Long,
        wantDepthVis: Boolean, tapUNorm: Float, tapVNorm: Float
    ): VisionResult? {
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val raw = nativeProcessFrame(
            yPlane.buffer, uPlane.buffer, vPlane.buffer,
            image.width, image.height,
            yPlane.rowStride, uPlane.rowStride, uPlane.pixelStride,
            timestampMs, wantDepthVis, tapUNorm, tapVNorm
        ) ?: return null
        if (raw.size < 14) return null

        val state = CalibrationState.fromCode(raw[0].toInt())
        val scale = raw[1]
        val inferMs = raw[2]
        val numPersons = raw[3].toInt()
        val numArucos = raw[4].toInt()
        val tapZ = raw[5]
        val depthMs = raw[6]
        val depthAgeMs = raw[7]
        val usingRemote = raw[8] > 0.5f
        val fbActive = raw[9] > 0.5f
        val localFps = raw[10]
        val aiFps = raw[11]
        val rttMs = raw[12]
        val srvMs = raw[13]

        var idx = 14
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
        return VisionResult(
            state, scale, inferMs, depthMs, depthAgeMs, localFps, aiFps, rttMs, srvMs,
            activeModelId, usingRemote, fbActive, tapZ, persons, arucos
        )
    }

    fun reloadDepthModel(profile: DepthModelProfile): Boolean {
        val ok = nativeReloadDepthModel(
            profile.id, profile.absolutePath, profile.inputWidth, profile.inputHeight,
            profile.norm, profile.threads, profile.ortFallbackThreads, profile.ep,
            profile.remoteHost, profile.remotePort, profile.remoteTimeoutMs,
            profile.remoteDetection, profile.fallbackLocalPath
        )
        if (ok) activeModelId = profile.id
        return ok
    }

    fun copyDepthRgba(outRgba: ByteArray): Boolean = nativeCopyDepthRgba(outRgba)

    private fun copyAsset(context: Context, assetPath: String, overwrite: Boolean = false): String {
        val outFile = File(context.filesDir, assetPath)
        outFile.parentFile?.mkdirs()
        if (overwrite || !outFile.exists()) {
            context.assets.open(assetPath).use { input ->
                outFile.outputStream().use { output -> input.copyTo(output) }
            }
        }
        return outFile.absolutePath
    }

    private external fun nativeInit(yoloPath: String, depthPath: String, intrinsicsPath: String, configPath: String): Boolean
    private external fun nativeProcessFrame(
        yBuffer: ByteBuffer, uBuffer: ByteBuffer, vBuffer: ByteBuffer,
        width: Int, height: Int, yRowStride: Int, uvRowStride: Int, uvPixelStride: Int,
        timestampMs: Long, wantDepthVis: Boolean, tapUNorm: Float, tapVNorm: Float
    ): FloatArray?
    private external fun nativeCopyDepthRgba(outRgba: ByteArray): Boolean
    private external fun nativeReloadDepthModel(
        id: String, modelPath: String, inputWidth: Int, inputHeight: Int,
        normType: String, numThreads: Int, fallbackThreads: Int, ep: String,
        remoteHost: String, remotePort: Int, remoteTimeoutMs: Int,
        remoteDetection: Boolean, fallbackLocalPath: String
    ): Boolean
}
