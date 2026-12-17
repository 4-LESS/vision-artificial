package com.robotvision.vision

enum class CalibrationState(val code: Int, val label: String) {
    CALIBRATED(0, "CALIBRATED"),
    DEGRADED(1, "DEGRADED"),
    NEEDS_RECALIBRATION(2, "NEEDS_RECAL");

    companion object {
        fun fromCode(code: Int): CalibrationState =
            entries.firstOrNull { it.code == code } ?: NEEDS_RECALIBRATION
    }
}

data class PersonBox(
    val uNorm: Float,
    val vNorm: Float,
    val widthNorm: Float,
    val heightNorm: Float,
    val zMeters: Float,
    val confidence: Float
)

data class ArucoMarker(
    val id: Int,
    val cornersNorm: FloatArray,
    val zRealMeters: Float
)

data class VisionResult(
    val state: CalibrationState,
    val scaleFactor: Float,
    val inferenceMs: Float,
    val depthInferenceMs: Float,
    val depthAgeMs: Float,
    val localLoopFps: Float,
    val aiEffectiveFps: Float,
    val rttMs: Float,
    val serverInferMs: Float,
    val activeDepthModelId: String,
    val usingRemoteDepth: Boolean,
    val remoteFallbackActive: Boolean,
    val tapZMeters: Float,
    val persons: List<PersonBox>,
    val arucos: List<ArucoMarker>
)
