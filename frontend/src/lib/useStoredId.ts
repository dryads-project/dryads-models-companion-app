import { useCallback, useState } from 'react'

export const ANALYZE_JOB_KEY = 'dryads_analyze_job' // sessionStorage
export const SIMULATION_KEY = 'dryads_simulation' // sessionStorage
export const MONITOR_JOB_KEY = 'dryads_monitor_job' // localStorage: monitors outlive the tab

/** An id kept in sessionStorage, so a running job survives switching
 * workspaces (routes unmount) and page reloads within the tab. */
export function useStoredId(key: string): [string | null, (id: string | null) => void] {
  const [id, setId] = useState<string | null>(() => sessionStorage.getItem(key))
  const set = useCallback(
    (next: string | null) => {
      if (next === null) sessionStorage.removeItem(key)
      else sessionStorage.setItem(key, next)
      setId(next)
    },
    [key],
  )
  return [id, set]
}
