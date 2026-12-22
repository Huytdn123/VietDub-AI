import React, { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Captions,
  Clock,
  FileText,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ScanText,
  Sparkles,
  Square,
  Trash2,
} from 'lucide-react'
import { api, Job, MediaFile, ProjectSummary } from '../lib/api'
import { OcrExtractionWorkbench } from '../components/OcrExtractionWorkbench'
import { RetranslateModal } from '../components/editor/RetranslateModal'
import {
  detectedCaseLabelVi,
  formatDurationHuman,
  formatElapsedSeconds,
  getActiveProjectIdSession,
  setActiveProjectIdSession,
  parseApiTimestampMs,
  formatRelativeDate,
  jobStateLabelVi,
  providerModeLabelVi,
  translationStyleLabelVi,
} from '../lib/utils'
import { Badge, Button, Card, CardContent, CardHeader, CardTitle, ProgressBar } from '../components/ui/primitives'

const ACTIVE_STATES = new Set([
  'PENDING',
  'PROBING',
  'EXTRACTING',
  'TRANSCRIBING',
  'TRANSLATING',
  'VALIDATING',
  'EXPORTING',
])

export function ProjectsPage() {
  const qc = useQueryClient()
  const [searchParams, setSearchParams] = useSearchParams()
  const querySelectedId = searchParams.get('id') || ''
  const sessionSelectedId = getActiveProjectIdSession()
  const selectedId = querySelectedId || sessionSelectedId

  const { data: projects = [], isLoading } = useQuery({
    queryKey: ['projects'],
    queryFn: api.listProjects,
    refetchInterval: 4000,
  })

  const selectedProject: ProjectSummary | undefined =
    projects.find((p) => p.id === selectedId) || projects[0]

  useEffect(() => {
    if (selectedProject?.id) {
      setActiveProjectIdSession(selectedProject.id)
    }
  }, [selectedProject?.id])

  const [sseJob, setSseJob] = useState<Partial<Job> | null>(null)
  const [deleteNotice, setDeleteNotice] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [retranslateOpen, setRetranslateOpen] = useState(false)
  const [showManualOcr, setShowManualOcr] = useState(false)
  const [modeByProject, setModeByProject] = useState<Record<string, string>>({})
  const activeJobId = selectedProject?.latest_job?.id
  const activeSubtitleMode =
    (selectedProject?.id && modeByProject[selectedProject.id]) ||
    selectedProject?.subtitle_mode ||
    'auto'

  const { data: appSettings } = useQuery({
    queryKey: ['settings'],
    queryFn: api.getSettings,
  })

  useEffect(() => {
    setSseJob(null)
    if (!activeJobId) return
    const es = new EventSource(`/api/jobs/${activeJobId}/events`)
    const handler = (ev: MessageEvent) => {
      try {
        const parsed = JSON.parse(ev.data)
        setSseJob(parsed)
        if (['COMPLETED', 'FAILED', 'CANCELLED', 'PAUSED'].includes(parsed.state)) {
          qc.invalidateQueries({ queryKey: ['projects'] })
          qc.invalidateQueries({ queryKey: ['dashboard'] })
        }
      } catch {
        // ignore keepalive
      }
    }
    es.addEventListener('job_snapshot', handler)
    es.addEventListener('job_progress', handler)
    es.addEventListener('job_paused', handler)
    es.addEventListener('job_failed', handler)
    es.addEventListener('job_cancelled', handler)
    return () => {
      es.close()
    }
  }, [activeJobId, qc])

  const resumeMut = useMutation({
    mutationFn: (jobId: string) => api.resumeJob(jobId),
    onMutate: () => setActionError(null),
    onSuccess: (resumed) => {
      setSseJob(resumed)
      qc.invalidateQueries({ queryKey: ['projects'] })
    },
    onError: (err: any) => setActionError(err?.message || 'Không thể tiếp tục tác vụ.'),
  })
  const pauseMut = useMutation({
    mutationFn: (jobId: string) => api.pauseJob(jobId),
    onSuccess: (paused) => {
      setSseJob(paused)
      qc.invalidateQueries({ queryKey: ['projects'] })
    },
  })
  const cancelMut = useMutation({
    mutationFn: (jobId: string) => api.cancelJob(jobId),
    onSuccess: (cancelled) => {
      setSseJob(cancelled)
      qc.invalidateQueries({ queryKey: ['projects'] })
    },
  })
  const retryMut = useMutation({
    mutationFn: (jobId: string) => api.retryJob(jobId),
    onSuccess: (retried) => {
      setSseJob(retried)
      qc.invalidateQueries({ queryKey: ['projects'] })
    },
  })
  const restartMut = useMutation({
    mutationFn: (jobId: string) => api.restartJob(jobId),
    onMutate: () => setActionError(null),
    onSuccess: (restarted) => {
      setSseJob(restarted)
      qc.invalidateQueries({ queryKey: ['projects'] })
      qc.invalidateQueries({ queryKey: ['subtitles'] })
      qc.invalidateQueries({ queryKey: ['dashboard'] })
    },
    onError: (err: any) => setActionError(err?.message || 'Không thể khởi động lại tác vụ.'),
  })
  const startMut = useMutation({
    mutationFn: ({
      projectId,
      translateEnabled,
      subtitleMode,
    }: {
      projectId: string
      translateEnabled: boolean
      subtitleMode?: string
    }) => {
      setActionError(null)
      return api.startJob(projectId, {
        translate_enabled: translateEnabled,
        subtitle_mode: subtitleMode || activeSubtitleMode || 'auto',
        provider_mode: selectedProject?.provider_mode || 'gemini_only',
        translation_style: selectedProject?.translation_style || 'natural',
        source_language: selectedProject?.source_language || 'auto',
        target_language: selectedProject?.target_language || 'vi',
      })
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['projects'] })
      qc.invalidateQueries({ queryKey: ['dashboard'] })
    },
    onError: (err) => setActionError((err as Error).message),
  })
  const deleteMut = useMutation({
    mutationFn: async (projectId: string) => {
      // Unmount OCR video preview & release any active <video> stream handle before backend deletes files on Windows
      setShowManualOcr(false)
      setSearchParams({})
      document.querySelectorAll('video').forEach((v) => {
        if (v.src && v.src.includes(projectId)) {
          v.pause()
          v.removeAttribute('src')
          v.load()
        }
      })
      await new Promise((r) => window.setTimeout(r, 60))
      return api.deleteProject(projectId)
    },
    onSuccess: (res, projectId) => {
      setSearchParams({})
      qc.removeQueries({ queryKey: ['project', projectId] })
      qc.removeQueries({ queryKey: ['subtitles', projectId] })
      qc.removeQueries({ queryKey: ['suggestions', projectId] })
      qc.removeQueries({ queryKey: ['export-jobs', projectId] })
      qc.removeQueries({ queryKey: ['ads-report', projectId] })
      qc.invalidateQueries({ queryKey: ['projects'] })
      qc.invalidateQueries({ queryKey: ['dashboard'] })
      qc.invalidateQueries({ queryKey: ['logs'] })
      const freedMb = ((res?.freed_bytes || 0) / (1024 * 1024)).toFixed(1)
      setDeleteNotice(
        `Đã xóa vĩnh viễn dự án & toàn bộ dữ liệu liên quan (gỡ ${res?.removed_files_count ?? 0} file, giải phóng ${freedMb} MB).`
      )
    },
  })

  const job = selectedProject?.latest_job
  const sseMatchesJob = Boolean(sseJob && job && (!('id' in sseJob && sseJob.id) && !(sseJob as any).job_id || (sseJob.id || (sseJob as any).job_id) === job.id))
  const sseAhead = (() => {
    if (!sseMatchesJob || !sseJob || !job) return false
    const sseActive = sseJob.state ? ACTIVE_STATES.has(sseJob.state) : false
    const dbActive = ACTIVE_STATES.has(job.state)
    // Prefer DB polling if SSE is still stuck in active state while DB already reached non-active, or DB progress is strictly ahead in the same active run
    if (sseActive && !dbActive) return false
    if (sseActive && dbActive && (job.progress_percent ?? 0) > (sseJob.progress_percent ?? 0)) return false
    return true
  })()
  const effectiveJob = sseAhead && sseJob ? sseJob : job
  const liveState = effectiveJob?.state
  const liveProgress = effectiveJob?.progress_percent ?? 0
  const liveMsg = effectiveJob?.current_step_message || ''
  const liveError = effectiveJob?.error_message
  const isRunning = liveState ? ACTIVE_STATES.has(liveState) : false

  const [nowMs, setNowMs] = useState(() => Date.now())
  useEffect(() => {
    if (!isRunning) return
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [isRunning])

  const liveCheckpoint = ((sseAhead && sseJob?.checkpoint_data) || job?.checkpoint_data || {}) as Record<string, any>
  const rawStageTimings = (liveCheckpoint.stage_timings || {}) as Record<
    string,
    { label?: string; status?: string; started_at?: string; finished_at?: string | null; base_elapsed_seconds?: number; elapsed_seconds?: number }
  >
  const chunkTimings = (liveCheckpoint.chunk_timings || {}) as Record<string, number>

  const stageOrder = [
    { key: 'probing', fallbackLabel: 'Phân tích video' },
    { key: 'extracting', fallbackLabel: 'Trích xuất phụ đề' },
    { key: 'ocr', fallbackLabel: 'Quét OCR phụ đề' },
    { key: 'audio_extract', fallbackLabel: 'Tách & chia audio' },
    { key: 'transcribing', fallbackLabel: 'Nhận diện giọng nói' },
    { key: 'translating', fallbackLabel: 'Dịch thuật AI' },
    { key: 'validating', fallbackLabel: 'Kiểm tra hợp lệ' },
  ]
  const stageItems = stageOrder
    .map(({ key, fallbackLabel }) => {
      const entry = rawStageTimings[key]
      if (!entry) return null
      let sec = Number(entry.elapsed_seconds ?? entry.base_elapsed_seconds ?? 0)
      if (entry.status === 'running' && entry.started_at && isRunning) {
        const stMs = parseApiTimestampMs(entry.started_at)
        if (Number.isFinite(stMs)) {
          sec = Math.max(sec, Number(entry.base_elapsed_seconds ?? 0) + Math.max(0, (nowMs - stMs) / 1000))
        }
      }
      return {
        key,
        label: entry.label || fallbackLabel,
        status: !isRunning && entry.status === 'running'
          ? (liveState === 'FAILED' ? 'failed' : liveState === 'CANCELLED' ? 'cancelled' : 'paused')
          : (entry.status || 'completed'),
        seconds: sec,
      }
    })
    .filter((x): x is { key: string; label: string; status: string; seconds: number } => Boolean(x))

  if (stageItems.length === 0 && job && selectedProject?.media?.ocr_elapsed_seconds && selectedProject.media.ocr_elapsed_seconds > 0) {
    stageItems.push({
      key: 'ocr',
      label: 'Quét OCR phụ đề',
      status: selectedProject.media.ocr_status === 'extracting' ? 'running' : 'completed',
      seconds: selectedProject.media.ocr_elapsed_seconds,
    })
  }

  const jobStartedIso = sseJob?.started_at || job?.started_at
  const jobFinishedIso = sseJob?.finished_at || job?.finished_at
  let wallElapsedSec: number | null = null
  if (jobStartedIso) {
    const stMs = parseApiTimestampMs(jobStartedIso)
    const enMs = jobFinishedIso ? parseApiTimestampMs(jobFinishedIso) : isRunning ? nowMs : parseApiTimestampMs(job?.updated_at) || stMs
    if (Number.isFinite(stMs) && Number.isFinite(enMs)) {
      wallElapsedSec = Math.max(0, (enMs - stMs) / 1000)
    }
  }
  const sumStageSec = stageItems.reduce((acc, s) => acc + s.seconds, 0)
  const displayTotalSec = stageItems.length > 0 ? sumStageSec : wallElapsedSec

  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">Quản lý dự án</h1>
          <p className="mt-1 text-sm text-slate-400">
            Theo dõi tiến độ realtime theo từng chunk, khôi phục job khi gián đoạn (Checkpoint/Resume) hoặc mở trình chỉnh sửa.
          </p>
        </div>
        <Link to="/new">
          <Button>+ Dự án mới</Button>
        </Link>
      </div>

      {deleteNotice && (
        <div className="flex items-center justify-between rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          <span>{deleteNotice}</span>
          <button
            type="button"
            onClick={() => setDeleteNotice(null)}
            className="text-emerald-300 underline hover:text-white"
          >
            Đóng
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Danh sách dự án */}
        <Card className="lg:col-span-1">
          <CardHeader>
            <CardTitle>Danh sách dự án ({projects.length})</CardTitle>
          </CardHeader>
          <CardContent className="max-h-[640px] divide-y divide-[#232734] overflow-y-auto p-0">
            {isLoading && <div className="p-4 text-sm text-slate-400">Đang tải...</div>}
            {!isLoading && projects.length === 0 && (
              <div className="p-6 text-center text-sm text-slate-400">Chưa có dự án nào.</div>
            )}
            {projects.map((p) => {
              const active = selectedProject?.id === p.id
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setSearchParams({ id: p.id })}
                  className={`w-full px-4 py-3.5 text-left transition-colors ${
                    active ? 'bg-[#315EFB]/15 border-l-2 border-l-[#315EFB]' : 'hover:bg-[#161922]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-sm font-medium text-white">{p.name}</span>
                    <Badge
                      tone={
                        p.status === 'completed'
                          ? 'success'
                          : p.status === 'failed'
                            ? 'danger'
                            : p.status === 'processing'
                              ? 'accent'
                              : 'neutral'
                      }
                    >
                      {p.status}
                    </Badge>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-slate-400">
                    <span>{p.media ? formatDurationHuman(p.media.duration_seconds) : 'Chưa có video'}</span>
                    {p.media?.source_format && (
                      <span className="uppercase text-slate-300">{p.media.source_format}</span>
                    )}
                    {p.media?.width && p.media?.height && (
                      <span>{p.media.width}x{p.media.height}</span>
                    )}
                    <span>• {p.segment_count} câu</span>
                  </div>
                  <div className="mt-1 flex items-center justify-between text-[10px] text-slate-500">
                    <span>{providerModeLabelVi(p.provider_mode)}</span>
                    <span>{formatRelativeDate(p.created_at)}</span>
                  </div>
                  {(() => {
                    const itemState = active ? (liveState || p.latest_job?.state) : p.latest_job?.state
                    const itemPct = active ? liveProgress : (p.latest_job?.progress_percent ?? 0)
                    if (!p.latest_job || !itemState || !ACTIVE_STATES.has(itemState)) return null
                    return (
                      <div className="mt-1.5 space-y-0.5">
                        <div className="flex justify-between text-[10px] text-[#7BA0FF]">
                          <span>{jobStateLabelVi(itemState)}</span>
                          <span>{itemPct.toFixed(0)}%</span>
                        </div>
                        <ProgressBar value={itemPct} />
                      </div>
                    )
                  })()}
                </button>
              )
            })}
          </CardContent>
        </Card>

        {/* Chi tiết dự án & Job */}
        <div className="space-y-6 lg:col-span-2">
          {!selectedProject ? (
            <Card>
              <CardContent className="p-8 text-center text-sm text-slate-400">
                Chọn một dự án ở cột bên trái để xem chi tiết.
              </CardContent>
            </Card>
          ) : (
            <>
              <Card>
                <CardHeader className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <CardTitle className="text-base">{selectedProject.name}</CardTitle>
                    <p className="mt-0.5 text-xs text-slate-400">
                      Tạo lúc {formatRelativeDate(selectedProject.created_at)} • {providerModeLabelVi(selectedProject.provider_mode)} •{' '}
                      {translationStyleLabelVi(selectedProject.translation_style)}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <Link to={`/editor/${selectedProject.id}`}>
                      <Button size="sm">
                        <Captions className="h-3.5 w-3.5" />
                        Mở Trình sửa phụ đề
                      </Button>
                    </Link>
                    <Button
                      size="sm"
                      variant="danger"
                      disabled={deleteMut.isPending}
                      onClick={() => {
                        if (
                          window.confirm(
                            `Xóa vĩnh viễn "${selectedProject.name}"?\nToàn bộ video gốc, âm thanh, phụ đề, bản xuất và lịch sử trong VietDub AI sẽ bị xóa hẳn khỏi máy (không giữ backup và không thể hoàn tác).`
                          )
                        ) {
                          deleteMut.mutate(selectedProject.id)
                        }
                      }}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      Xóa
                    </Button>
                  </div>
                </CardHeader>
                <CardContent className="space-y-4 text-xs">
                  {selectedProject.media ? (
                    <div className="grid grid-cols-1 gap-3 rounded-lg border border-[#232734] bg-[#0E1016] p-4 sm:grid-cols-3">
                      <div>
                        <span className="text-slate-500">File video &amp; Định dạng:</span>
                        <div className="mt-0.5 truncate font-medium text-white">
                          {selectedProject.media.original_filename}{' '}
                          <Badge tone="neutral">{(selectedProject.media.source_format || 'mp4').toUpperCase()}</Badge>
                        </div>
                      </div>
                      <div>
                        <span className="text-slate-500">Thông số kỹ thuật:</span>
                        <div className="mt-0.5 font-medium text-white">
                          {formatDurationHuman(selectedProject.media.duration_seconds)} •{' '}
                          {selectedProject.media.width || '—'}x{selectedProject.media.height || '—'}
                          {selectedProject.media.fps ? ` • ${selectedProject.media.fps}fps` : ''}
                          {selectedProject.media.video_codec ? ` • ${selectedProject.media.video_codec}` : ''}
                        </div>
                      </div>
                      <div>
                        <span className="text-slate-500">Nguồn phụ đề &amp; Trạng thái:</span>
                        <div className="mt-0.5 font-medium text-[#7BA0FF]">
                          {detectedCaseLabelVi(selectedProject.media.detected_case)}
                        </div>
                      </div>
                      <div>
                        <span className="text-slate-500">Số câu &amp; Ngôn ngữ:</span>
                        <div className="mt-0.5 font-medium text-white">
                          {selectedProject.segment_count} câu ({selectedProject.source_language} → {selectedProject.target_language})
                        </div>
                      </div>
                      <div>
                        <span className="text-slate-500">Thời gian xử lý:</span>
                        <div className="mt-0.5 flex items-center gap-1.5 font-medium text-white">
                          <Clock className="h-3.5 w-3.5 text-[#7BA0FF]" />
                          {displayTotalSec !== null ? formatElapsedSeconds(displayTotalSec) : <span className="text-slate-400">Chưa chạy</span>}
                        </div>
                      </div>
                      <div>
                        <span className="text-slate-500">Cấu hình AI &amp; Style:</span>
                        <div className="mt-0.5 font-medium text-slate-200">
                          {providerModeLabelVi(selectedProject.provider_mode)} • {translationStyleLabelVi(selectedProject.translation_style)}
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="text-slate-400">Dự án này chưa có video đầu vào.</div>
                  )}

                  {job ? (
                    <div className="space-y-4 rounded-xl border border-[#282D3C] bg-[#0E1016] p-4">
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-semibold text-white">Tiến trình xử lý</span>
                          <Badge
                            tone={
                              liveState === 'COMPLETED'
                                ? 'success'
                                : liveState === 'FAILED'
                                  ? 'danger'
                                  : liveState === 'CANCELLED'
                                    ? 'warning'
                                    : 'accent'
                            }
                          >
                            {jobStateLabelVi(liveState || job.state)}
                          </Badge>
                        </div>

                        <div className="flex flex-wrap items-center gap-2">
                          {isRunning && (
                            <>
                              <Button
                                size="sm"
                                variant="secondary"
                                onClick={() => pauseMut.mutate(job.id)}
                                disabled={pauseMut.isPending}
                              >
                                <Pause className="h-3.5 w-3.5" />
                                Tạm dừng
                              </Button>
                              <Button
                                size="sm"
                                variant="danger"
                                onClick={() => cancelMut.mutate(job.id)}
                                disabled={cancelMut.isPending}
                              >
                                <Square className="h-3.5 w-3.5" />
                                Hủy tác vụ
                              </Button>
                            </>
                          )}
                          {(liveState === 'PAUSED' || liveState === 'FAILED' || liveState === 'CANCELLED') && (() => {
                            const isWindingDown = liveState === 'PAUSED' && Boolean(liveCheckpoint.worker_winding_down)
                            return (
                              <Button
                                size="sm"
                                onClick={() => resumeMut.mutate(job.id)}
                                disabled={resumeMut.isPending || restartMut.isPending || isWindingDown}
                              >
                                <Play className="h-3.5 w-3.5" />
                                {isWindingDown ? 'Đang chốt bước hiện tại...' : 'Tiếp tục (Resume)'}
                              </Button>
                            )
                          })()}
                          {!isRunning && selectedProject.segment_count > 0 && (
                            <Button
                              size="sm"
                              variant="outline"
                              disabled={restartMut.isPending || resumeMut.isPending}
                              onClick={() => setRetranslateOpen(true)}
                            >
                              <Sparkles className="h-3.5 w-3.5 text-[#7BA0FF]" />
                              Dịch lại (Đổi Model)
                            </Button>
                          )}
                          {!isRunning && (
                            <Button
                              size="sm"
                              variant="secondary"
                              disabled={restartMut.isPending || resumeMut.isPending}
                              onClick={() => {
                                if (
                                  window.confirm(
                                    'Làm lại từ đầu sẽ xóa tiến trình, các chunk và phụ đề đã quét ở lần chạy trước để chạy lại từ 0% (vùng OCR đã chọn vẫn được giữ nguyên). Bạn chắc chắn muốn làm lại từ đầu?'
                                  )
                                ) {
                                  restartMut.mutate(job.id)
                                }
                              }}
                            >
                              <RotateCcw className="h-3.5 w-3.5" />
                              {restartMut.isPending ? 'Đang tạo lại...' : 'Làm lại từ đầu'}
                            </Button>
                          )}
                          {!isRunning &&
                            selectedProject.media &&
                            (!selectedProject.media.has_valid_subtitle_track ||
                              selectedProject.media.detected_case !== 'CASE_A_SUBTITLE_TRACK' ||
                              activeSubtitleMode === 'ocr_burned_in' ||
                              activeSubtitleMode === 'ocr_plus_asr' ||
                              stageItems.some((s) => s.key === 'ocr')) && (
                              <Button
                                size="sm"
                                variant="outline"
                                onClick={() => setShowManualOcr((v) => !v)}
                              >
                                <ScanText className="h-3.5 w-3.5" />
                                {showManualOcr ? 'Ẩn vùng OCR' : 'Chọn vùng OCR'}
                              </Button>
                            )}
                          {job.failed_chunks > 0 && !isRunning && (
                            <Button
                              size="sm"
                              variant="secondary"
                              onClick={() => retryMut.mutate(job.id)}
                              disabled={retryMut.isPending || restartMut.isPending}
                            >
                              <RotateCcw className="h-3.5 w-3.5" />
                              Thử lại chunk lỗi ({job.failed_chunks})
                            </Button>
                          )}
                        </div>
                      </div>

                      <div className="space-y-1.5">
                        <div className="flex justify-between text-xs text-slate-300">
                          <span>{liveMsg}</span>
                          <span className="font-semibold text-white">{liveProgress.toFixed(1)}%</span>
                        </div>
                        <ProgressBar value={liveProgress} />
                      </div>

                      {(stageItems.length > 0 || displayTotalSec !== null) && (
                        <div className="rounded-lg border border-[#232734] bg-[#12141B] p-3">
                          <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
                            <span className="inline-flex items-center gap-1.5 font-medium text-slate-300">
                              <Clock className="h-3.5 w-3.5 text-[#7BA0FF]" />
                              Thời gian xử lý các công đoạn
                            </span>
                            {displayTotalSec !== null && (
                              <span className="font-mono font-semibold text-white">
                                Tổng: {formatElapsedSeconds(displayTotalSec)}
                              </span>
                            )}
                          </div>
                          <div className="flex flex-wrap gap-2">
                            {stageItems.map((st) => (
                              <div
                                key={st.key}
                                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] ${
                                  st.status === 'running'
                                    ? 'border-[#315EFB]/50 bg-[#315EFB]/15 text-[#9BB7FF]'
                                    : st.status === 'failed'
                                      ? 'border-rose-500/40 bg-rose-500/10 text-rose-200'
                                      : 'border-[#262B38] bg-[#0B0C10] text-slate-200'
                                }`}
                              >
                                <span
                                  className={`h-1.5 w-1.5 rounded-full ${
                                    st.status === 'running'
                                      ? 'animate-pulse bg-[#7BA0FF]'
                                      : st.status === 'failed'
                                        ? 'bg-rose-400'
                                        : 'bg-emerald-400'
                                  }`}
                                />
                                <span className="text-slate-400">{st.label}:</span>
                                <span className="font-mono font-semibold text-white">
                                  {formatElapsedSeconds(st.seconds)}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {liveError && liveState === 'FAILED' && (
                        <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                          {liveError}
                        </div>
                      )}

                      {job.chunks.length > 0 && (
                        <div className="space-y-2 pt-2">
                          <div className="flex items-center justify-between text-xs text-slate-400">
                            <span>Chi tiết các đoạn audio (Chunks): {job.completed_chunks}/{job.total_chunks} hoàn tất</span>
                            <button
                              type="button"
                              onClick={() => qc.invalidateQueries({ queryKey: ['projects'] })}
                              className="inline-flex items-center gap-1 text-[#7BA0FF] hover:underline"
                            >
                              <RefreshCw className="h-3 w-3" /> Làm mới
                            </button>
                          </div>
                          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                            {job.chunks.map((ch) => (
                              <div
                                key={ch.id}
                                className="rounded-md border border-[#232734] bg-[#12141B] p-2.5 text-[11px]"
                                title={ch.error_message || ''}
                              >
                                <div className="flex items-center justify-between">
                                  <span className="font-medium text-slate-200">Chunk #{ch.chunk_index + 1}</span>
                                  <Badge
                                    tone={
                                      ch.status === 'COMPLETED'
                                        ? 'success'
                                        : ch.status === 'FAILED'
                                          ? 'danger'
                                          : ch.status === 'RUNNING'
                                            ? 'accent'
                                            : 'neutral'
                                    }
                                  >
                                    {ch.status}
                                  </Badge>
                                </div>
                                <div className="mt-1 flex items-center justify-between text-slate-400">
                                  <span>{formatDurationHuman(ch.start_seconds)} – {formatDurationHuman(ch.end_seconds)}</span>
                                  {typeof chunkTimings[String(ch.chunk_index)] === 'number' && (
                                    <span className="font-mono text-[10px] text-slate-300">
                                      {formatElapsedSeconds(chunkTimings[String(ch.chunk_index)])}
                                    </span>
                                  )}
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="space-y-3 rounded-xl border border-[#282D3C] bg-[#0E1016] p-4 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <div className="text-sm font-semibold text-white">Chọn nguồn &amp; Bắt đầu xử lý</div>
                          <p className="mt-0.5 text-slate-400">
                            {selectedProject.media
                              ? 'Có thể chuyển đổi giữa Quét chữ (OCR) và Nhận diện giọng nói (ASR); phụ đề tách ra sẽ vào thẳng Trình sửa phụ đề.'
                              : 'Dự án chưa có video đầu vào.'}
                          </p>
                        </div>
                        {selectedProject.media && (
                          <div className="flex flex-wrap items-center gap-2">
                            <Button
                              size="sm"
                              disabled={startMut.isPending}
                              onClick={() =>
                                startMut.mutate({
                                  projectId: selectedProject.id,
                                  translateEnabled: true,
                                  subtitleMode: activeSubtitleMode,
                                })
                              }
                            >
                              <Sparkles className="h-3.5 w-3.5" />
                              {startMut.isPending ? 'Đang khởi tạo...' : 'Bắt đầu xử lý (Tạo phụ đề + Dịch)'}
                            </Button>
                            <Button
                              size="sm"
                              variant="secondary"
                              disabled={startMut.isPending}
                              onClick={() =>
                                startMut.mutate({
                                  projectId: selectedProject.id,
                                  translateEnabled: false,
                                  subtitleMode: activeSubtitleMode,
                                })
                              }
                            >
                              <FileText className="h-3.5 w-3.5" />
                              Chỉ tạo phụ đề gốc
                            </Button>
                            {(!selectedProject.media.has_valid_subtitle_track ||
                              selectedProject.media.detected_case !== 'CASE_A_SUBTITLE_TRACK' ||
                              activeSubtitleMode === 'ocr_burned_in' ||
                              activeSubtitleMode === 'ocr_plus_asr') && (
                              <Button
                                size="sm"
                                variant="outline"
                                onClick={() => setShowManualOcr((v) => !v)}
                              >
                                <ScanText className="h-3.5 w-3.5" />
                                {showManualOcr ? 'Ẩn vùng OCR' : 'Chọn vùng OCR'}
                              </Button>
                            )}
                          </div>
                        )}
                      </div>

                      {selectedProject.media && (
                        <div className="flex flex-wrap items-center gap-1.5 pt-1">
                          <span className="mr-1 text-[11px] text-slate-400">Nguồn lấy phụ đề:</span>
                          {[
                            {
                              id: 'auto',
                              label: 'Tự động',
                              disabled: false,
                            },
                            {
                              id: 'ocr_burned_in',
                              label: 'OCR chữ trên video',
                              disabled: false,
                            },
                            {
                              id: 'transcribe_audio',
                              label: 'Nhận diện giọng nói (ASR)',
                              disabled: !selectedProject.media.has_audio,
                            },
                            {
                              id: 'ocr_plus_asr',
                              label: 'OCR + ASR',
                              disabled: !selectedProject.media.has_audio,
                            },
                          ].map((opt) => (
                            <button
                              key={opt.id}
                              type="button"
                              disabled={opt.disabled}
                              onClick={() => {
                                setModeByProject((prev) => ({ ...prev, [selectedProject.id]: opt.id }))
                                api.updateProject(selectedProject.id, { subtitle_mode: opt.id }).catch(() => {})
                              }}
                              className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors disabled:opacity-40 ${
                                activeSubtitleMode === opt.id
                                  ? 'border-[#315EFB] bg-[#315EFB]/20 text-white'
                                  : 'border-[#252B3B] bg-[#0B0C10] text-slate-400 hover:text-white'
                              }`}
                            >
                              {opt.label}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {actionError && (
                    <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                      {actionError}
                    </div>
                  )}

                  {selectedProject.media &&
                    showManualOcr &&
                    (!selectedProject.media.has_valid_subtitle_track ||
                      selectedProject.media.detected_case !== 'CASE_A_SUBTITLE_TRACK' ||
                      activeSubtitleMode === 'ocr_burned_in' ||
                      activeSubtitleMode === 'ocr_plus_asr' ||
                      stageItems.some((s) => s.key === 'ocr')) && (
                      <OcrExtractionWorkbench
                        projectId={selectedProject.id}
                        media={selectedProject.media}
                        appSettings={appSettings}
                        onMediaUpdated={(nextMedia: MediaFile) => {
                          qc.setQueryData<ProjectSummary[]>(['projects'], (prev) =>
                            prev
                              ? prev.map((p) =>
                                  p.id === selectedProject.id
                                    ? {
                                        ...p,
                                        media: nextMedia,
                                        segment_count: nextMedia.ocr_segment_count ?? p.segment_count,
                                      }
                                    : p
                                )
                              : prev
                          )
                        }}
                        onStartTranslation={() =>
                          startMut.mutate({ projectId: selectedProject.id, translateEnabled: true })
                        }
                        isStartingJob={startMut.isPending}
                      />
                    )}
                </CardContent>
              </Card>

              <RetranslateModal
                open={retranslateOpen}
                onClose={() => setRetranslateOpen(false)}
                projectId={selectedProject.id}
                projectName={selectedProject.name}
                currentStyle={selectedProject.translation_style || 'natural'}
                totalSegmentsCount={selectedProject.segment_count}
                initialScope="all"
                onCompleted={(completedJob) => setSseJob(completedJob)}
              />
            </>
          )}
        </div>
      </div>
    </div>
  )
}
