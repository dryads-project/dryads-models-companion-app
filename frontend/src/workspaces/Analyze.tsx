import ResultsPanel from '../analyze/ResultsPanel'
import SetupPanel from '../analyze/SetupPanel'
import { ANALYZE_JOB_KEY, useStoredId } from '../lib/useStoredId'

export default function Analyze() {
  const [jobId, setJobId] = useStoredId(ANALYZE_JOB_KEY)
  return jobId ? (
    <ResultsPanel jobId={jobId} onReset={() => setJobId(null)} />
  ) : (
    <SetupPanel onStarted={setJobId} />
  )
}
