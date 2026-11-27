import { useEffect, useState } from 'react'
import { api } from './api'

/** Latest annotated preview frame (a base64 JPEG) published by a running job,
 * or null before the first one. Reconnects with backoff while enabled. */
export function useJobFrames(jobId: string, enabled: boolean): string | null {
  const [jpeg, setJpeg] = useState<string | null>(null)

  useEffect(() => {
    if (!enabled) return
    let socket: WebSocket | null = null
    let retryTimer: number | undefined
    let attempts = 0
    let disposed = false

    const connect = () => {
      socket = new WebSocket(api.jobEventsUrl(jobId))
      socket.onopen = () => {
        attempts = 0
      }
      socket.onmessage = (event) => {
        try {
          const message = JSON.parse(event.data as string) as { type?: string; jpeg?: string }
          if (message.type === 'frame' && message.jpeg) setJpeg(message.jpeg)
        } catch {
          // not a JSON event; ignore
        }
      }
      socket.onclose = () => {
        if (disposed) return
        attempts += 1
        retryTimer = window.setTimeout(connect, Math.min(1000 * 2 ** attempts, 15_000))
      }
    }
    connect()

    return () => {
      disposed = true
      window.clearTimeout(retryTimer)
      socket?.close()
    }
  }, [jobId, enabled])

  return jpeg
}
