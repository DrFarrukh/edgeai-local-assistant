import type { WeatherData } from '../lib/types'

const ICONS: Record<string, string> = {
  clear: '☀️',
  partly: '⛅',
  cloudy: '☁️',
  fog: '🌫️',
  drizzle: '🌦️',
  rain: '🌧️',
  sleet: '🌨️',
  snow: '❄️',
  thunder: '⛈️',
}

function iconFor(group: string): string {
  return ICONS[group] ?? '⛅'
}

/** Gemini-style weather card: current conditions + hourly strip. */
export function WeatherCard({ data }: { data: WeatherData }) {
  const dateLabel = new Date().toLocaleDateString(undefined, {
    weekday: 'long',
    month: 'long',
    day: 'numeric',
  })
  const place = [data.place, data.region, data.country].filter(Boolean).join(', ')

  return (
    <div className="my-3 overflow-hidden rounded-[1.5rem] border border-line bg-surface2">
      <div className="px-5 pt-4">
        <div className="flex items-start justify-between gap-4">
          <div className="min-w-0">
            <div className="text-[0.82rem] text-muted">
              {dateLabel} · <span className="text-soft">{place}</span>
            </div>
            <div className="mt-1 flex items-center gap-2">
              <span className="text-[2.6rem] leading-none text-app">
                {data.temp ?? '—'}°
              </span>
              <span className="text-[1.7rem] leading-none">{iconFor(data.group)}</span>
            </div>
            <div className="mt-1 text-[0.9rem] text-soft">{data.condition}</div>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[0.84rem] text-muted">
          <span>
            High <span className="text-soft">{data.high}°</span> · Low{' '}
            <span className="text-soft">{data.low}°</span>
          </span>
          <span>
            💧 Precip <span className="text-soft">{Math.round((data.precip_now ?? 0) * 100) / 100} mm</span>
          </span>
          <span>
            Humidity <span className="text-soft">{data.humidity}%</span>
          </span>
          <span>
            💨 <span className="text-soft">{data.wind} km/h</span>
          </span>
        </div>
      </div>

      {/* Hourly strip */}
      {data.hourly.length > 0 && (
        <div className="mt-3 flex gap-1 overflow-x-auto px-3 pb-3">
          {data.hourly.map((h, i) => (
            <div
              key={`${h.time}-${i}`}
              className="flex min-w-[54px] flex-col items-center gap-1 rounded-xl px-1.5 py-2 text-center"
            >
              <span className="text-[0.72rem] text-muted">{h.time}</span>
              <span className="text-[1.1rem] leading-none">{iconFor(h.group)}</span>
              {h.precip != null && h.precip > 0 ? (
                <span className="text-[0.66rem] text-brand-blue">{Math.round(h.precip * 100)}%</span>
              ) : (
                <span className="text-[0.66rem] text-transparent">0</span>
              )}
              <span className="text-[0.85rem] text-soft">{h.temp != null ? `${h.temp}°` : '—'}</span>
            </div>
          ))}
        </div>
      )}

      <div className="flex items-center justify-between border-t border-line px-5 py-1.5 text-[0.7rem] text-faint">
        <span>Live forecast</span>
        <span className="uppercase tracking-wide">{data.attribution}</span>
      </div>
    </div>
  )
}
