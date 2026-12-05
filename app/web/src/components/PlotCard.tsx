import { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

export interface PlotFigure {
  data: unknown[]
  layout?: Record<string, unknown>
}

/** Lightweight Plotly figure (interactive pan/zoom/hover). */
export function PlotCard({ figure }: { figure: PlotFigure }) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el || !figure) return
    const layout = {
      ...figure.layout,
      autosize: true,
      margin: { l: 40, r: 20, t: figure.layout?.title ? 40 : 20, b: 30 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: '#c9d1d9' },
    }
    Plotly.react(el, figure.data as Plotly.Data[], layout, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
    })
    return () => {
      Plotly.purge(el)
    }
  }, [figure])

  return (
    <div className="my-3 overflow-hidden rounded-2xl border border-line bg-surface2">
      <div ref={ref} className="h-[360px] w-full" />
    </div>
  )
}
