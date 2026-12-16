package com.robotvision.ui

import android.content.Context
import android.graphics.Color
import android.view.Gravity
import android.widget.Button
import android.widget.FrameLayout
import android.widget.TextView
import com.robotvision.vision.VisionResult

enum class ViewMode(val label: String) {
    NORMAL("Vista: Normal"),
    DEPTH_FULL("Vista: Mapa Calor"),
    DEPTH_OVERLAY("Vista: Superpuesta")
}

class HudController(context: Context) {
    val metricsText = TextView(context).apply {
        setTextColor(Color.WHITE)
        setBackgroundColor(0x88000000.toInt())
        textSize = 14f
        setPadding(16, 8, 16, 8)
        text = "FPS: -- | -- ms"
    }

    var viewMode: ViewMode = ViewMode.NORMAL
        private set

    val viewModeButton = Button(context).apply {
        text = viewMode.label
        setOnClickListener {
            val modes = ViewMode.entries
            viewMode = modes[(viewMode.ordinal + 1) % modes.size]
            text = viewMode.label
        }
    }

    fun attachTo(root: FrameLayout) {
        val topRight = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.END
        ).apply { setMargins(16, 16, 16, 16) }
        root.addView(metricsText, topRight)

        val bottomRight = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.END
        ).apply { setMargins(16, 16, 16, 16) }
        root.addView(viewModeButton, bottomRight)
    }

    fun updateMetrics(result: VisionResult) {
        val fps = if (result.inferenceMs > 0f) 1000f / result.inferenceMs else 0f
        metricsText.post {
            metricsText.text = String.format("FPS: %.1f | %.1f ms", fps, result.inferenceMs)
        }
    }
}
