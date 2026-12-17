package com.robotvision.ui

import android.content.Context
import android.graphics.Color
import android.view.Gravity
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.Spinner
import android.widget.TextView
import com.robotvision.vision.DepthModelProfile
import com.robotvision.vision.VisionResult

enum class ViewMode(val label: String) {
    NORMAL("Vista: Normal"),
    DEPTH_FULL("Vista: Mapa Calor"),
    DEPTH_OVERLAY("Vista: Superpuesta")
}

class HudController(
    private val context: Context,
    private val onSelectModel: (DepthModelProfile) -> Unit,
    private val onRefreshModels: () -> Unit
) {
    val metricsText = TextView(context).apply {
        setTextColor(Color.WHITE)
        setBackgroundColor(0x88000000.toInt())
        textSize = 13f
        setPadding(16, 8, 16, 8)
        text = "[default] | FPS: -- | Depth: -- ms | Total: -- ms"
    }

    var viewMode: ViewMode = ViewMode.NORMAL
        private set

    private val viewModeButton = Button(context).apply {
        text = viewMode.label
        setOnClickListener {
            val modes = ViewMode.entries
            viewMode = modes[(viewMode.ordinal + 1) % modes.size]
            text = viewMode.label
        }
    }

    private val modelSpinner = Spinner(context).apply {
        setBackgroundColor(0x88000000.toInt())
    }
    private val refreshButton = Button(context).apply {
        text = "Refrescar"
        setOnClickListener { onRefreshModels() }
    }
    private val loadingText = TextView(context).apply {
        setTextColor(Color.YELLOW)
        setBackgroundColor(0xAA000000.toInt())
        setPadding(12, 6, 12, 6)
        text = "Cargando modelo..."
        visibility = View.GONE
    }

    private var profiles: List<DepthModelProfile> = emptyList()
    private var suppressSpinnerCallback = false

    fun attachTo(root: FrameLayout) {
        val topRight = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.END
        ).apply { setMargins(16, 16, 16, 16) }
        root.addView(metricsText, topRight)

        val bottomLeft = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(modelSpinner)
            addView(refreshButton)
            addView(loadingText)
        }
        val bottomLeftParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.START
        ).apply { setMargins(16, 16, 16, 16) }
        root.addView(bottomLeft, bottomLeftParams)

        val bottomRight = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.END
        ).apply { setMargins(16, 16, 16, 16) }
        root.addView(viewModeButton, bottomRight)
    }

    fun setModels(newProfiles: List<DepthModelProfile>) {
        profiles = newProfiles
        val labels = if (profiles.isEmpty()) listOf("default") else profiles.map { it.id }
        suppressSpinnerCallback = true
        modelSpinner.adapter = ArrayAdapter(context, android.R.layout.simple_spinner_dropdown_item, labels)
        modelSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (suppressSpinnerCallback) {
                    suppressSpinnerCallback = false
                    return
                }
                if (position in profiles.indices) onSelectModel(profiles[position])
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
    }

    fun setLoading(loading: Boolean) {
        loadingText.post { loadingText.visibility = if (loading) View.VISIBLE else View.GONE }
    }

    fun updateMetrics(result: VisionResult) {
        val fps = if (result.inferenceMs > 0f) 1000f / result.inferenceMs else 0f
        metricsText.post {
            val badge = when {
                result.usingRemoteDepth && result.remoteFallbackActive -> " | LOCAL FALLBACK"
                result.usingRemoteDepth -> " | REMOTE GPU"
                else -> ""
            }
            val color = when {
                result.usingRemoteDepth && result.remoteFallbackActive -> 0xFFFFB300.toInt()
                result.usingRemoteDepth -> Color.CYAN
                result.depthAgeMs > 150f -> Color.YELLOW
                else -> Color.WHITE
            }
            metricsText.setTextColor(color)
            metricsText.text = String.format(
                "[%s]%s | Main: %.1f FPS | Depth: %.0f ms (age: %.0f ms)",
                result.activeDepthModelId, badge, fps, result.depthInferenceMs, result.depthAgeMs
            )
        }
    }
}
