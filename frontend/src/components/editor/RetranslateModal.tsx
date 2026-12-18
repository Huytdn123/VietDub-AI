import React, { useEffect, useMemo, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Loader2, RefreshCw, Sparkles, Square, X } from 'lucide-react'
import { api, Job } from '../../lib/api'
import { Button, Label, ProgressBar, Select } from '../ui/primitives'

interface RetranslateModalProps {
  open: boolean
  onClose: () => void
  projectId: string
  projectName?: string
  currentStyle?: string
  totalSegmentsCount: number
  initialScope?: 'all' | 'untranslated_or_flagged' | 'selected'
  selectedSegments?: Array<{ id: string; segment_index: number; original_text: string }>
  onCompleted?: (job: Job) => void
}

export const RetranslateModal: React.FC<RetranslateModalProps> = ({
  open,
  onClose,
  projectId,
  projectName,
  currentStyle = 'natural',
  totalSegmentsCount,
  initialScope = 'all',
  selectedSegments = [],
  onCompleted,
}) => {
  const qc = useQueryClient()
  const { data: providersStatus } = useQuery({
    queryKey: ['providers-status'],
    queryFn: api.getProvidersStatus,
    enabled: open,
  })

  const defaultTrModel: string = providersStatus?.gemini?.translation_model || 'gemini-4-hydrogen'
  const curatedModels: Array<{ id: string; label: string; roles: string[]; notes?: string }> =
    providersStatus?.gemini?.curated_models || []

  const [selectedModel, setSelectedModel] = useState(defaultTrModel)
  const [translationStyle, setTranslationStyle] = useState(currentStyle || 'natural')
  const [scope, setScope] = useState<'all' | 'untranslated_or_flagged' | 'selected'>(initialScope)
  const [preserveManualEdits, setPreserveManualEdits] = useState(false)
  const [saveAsDefault, setSaveAsDefault] = useState(false)
  const [liveModels, setLiveModels] = useState<Array<{ id: string; label: string }>>([])
  const [activeJob, setActiveJob] = useState<Job | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const wasOpenRef = useRef(false)
  const activeJobRef = useRef<Job | null>(null)
  const onCompletedRef = useRef(onCompleted)
  const onCloseRef = useRef(onClose)
  activeJobRef.current = activeJob
  onCompletedRef.current = onCompleted
  onCloseRef.current = onClose

  useEffect(() => {
    if (open && !wasOpenRef.current) {
      setSelectedModel(defaultTrModel)
      setTranslationStyle(currentStyle || 'natural')
      setScope(initialScope === 'selected' && selectedSegments.length === 0 ? 'all' : initialScope)
      setPreserveManualEdits(false)
      setSaveAsDefault(false)
      setErrorMsg(null)
      setActiveJob(null)
    }
    wasOpenRef.current = open
  }, [open, defaultTrModel, currentStyle, initialScope, selectedSegments.length])

  const fetchModelsMut = useMutation({
    mutationFn: () => api.fetchGeminiModels({}),
    onSuccess: (res) => {
      const models = (res?.models || []) as Array<{ id: string; label: string }>
      setLiveModels(models)
    },
    onError: (err) => setErrorMsg((err as Error).message),
  })

  const startMut = useMutation({
    mutationFn: () =>
      api.retranslateProject(projectId, {
        model: selectedModel,
        translation_style: translationStyle,
        scope,
        selected_segment_ids: scope === 'selected' ? selectedSegments.map((s) => s.id) : [],
        preserve_manual_edits: scope === 'selected' ? false : preserveManualEdits,
        save_model_as_default: saveAsDefault,
      }),
    onMutate: () => setErrorMsg(null),
    onSuccess: (job) => {
      setActiveJob(job)
      qc.invalidateQueries({ queryKey: ['projects'] })
      if (saveAsDefault) {
        qc.invalidateQueries({ queryKey: ['providers-status'] })
      }
    },
    onError: (err) => setErrorMsg((err as Error).message),
  })

  const cancelMut = useMutation({
    mutationFn: (jobId: string) => api.cancelJob(jobId),
    onSuccess: (job) => setActiveJob(job),
    onError: (err) => setErrorMsg((err as Error).message),
  })

  useEffect(() => {
    const jobId = activeJob?.id
    if (!open || !jobId) return

    const es = new EventSource(`/api/jobs/${jobId}/events`)
    const handleEvent = (ev: MessageEvent) => {
      try {
        const data = JSON.parse(ev.data)
        const base = activeJobRef.current
        if (!base) return
        const nextState: string = data.state || base.state
        const nextJob: Job = {
          ...base,
          state: nextState,
          progress_percent: data.progress_percent ?? base.progress_percent,
          current_step_message: data.current_step_message ?? base.current_step_message,
          error_message: data.error_message ?? null,
        }
        activeJobRef.current = nextJob
        setActiveJob(nextJob)
        if (nextState === 'COMPLETED') {
          es.close()
          qc.invalidateQueries({ queryKey: ['subtitles', projectId] })
          qc.invalidateQueries({ queryKey: ['history', projectId] })
          qc.invalidateQueries({ queryKey: ['projects'] })
          qc.invalidateQueries({ queryKey: ['dashboard'] })
          onCompletedRef.current?.(nextJob)
          onCloseRef.current()
        } else if (nextState === 'FAILED' || nextState === 'CANCELLED') {
          es.close()
          setErrorMsg(nextJob.error_message || 'Tác vụ dịch lại đã dừng.')
          qc.invalidateQueries({ queryKey: ['projects'] })
        }
      } catch {
        // ignore parse errors
      }
    }
    es.addEventListener('job_snapshot', handleEvent)
    es.addEventListener('job_progress', handleEvent)
    es.addEventListener('job_failed', handleEvent)
    es.addEventListener('job_cancelled', handleEvent)
    return () => {
      es.close()
    }
  }, [open, activeJob?.id, projectId, qc])

  const modelOptions = useMemo(() => {
    const map = new Map<string, { id: string; label: string; notes?: string }>()
    for (const m of curatedModels) {
      if (m.roles.includes('translation') || m.id === selectedModel || m.id === defaultTrModel) {
        map.set(m.id, { id: m.id, label: m.label, notes: m.notes })
      }
    }
    for (const m of liveModels) {
      if (!map.has(m.id)) {
        map.set(m.id, { id: m.id, label: m.label || m.id })
      }
    }
    if (selectedModel && !map.has(selectedModel)) {
      map.set(selectedModel, { id: selectedModel, label: selectedModel })
    }
    return Array.from(map.values())
  }, [curatedModels, liveModels, selectedModel, defaultTrModel])

  if (!open) return null

  const isRunning = Boolean(
    activeJob && !['COMPLETED', 'FAILED', 'CANCELLED'].includes(activeJob.state)
  )

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-xl rounded-2xl border border-[#2A3040] bg-[#12141B] shadow-2xl">
        <div className="flex items-center justify-between border-b border-[#232734] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <Sparkles className="h-4 w-4 text-[#7BA0FF]" />
            <div>
              <h2 className="text-sm font-semibold text-white">Dịch lại phụ đề (Đổi Model AI)</h2>
              {projectName && <p className="text-[11px] text-slate-400 line-clamp-1">{projectName}</p>}
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={isRunning}
            className="rounded-lg p-1 text-slate-400 hover:bg-[#1E2330] hover:text-white disabled:opacity-40"
            title={isRunning ? 'Vui lòng hủy hoặc chờ dịch xong' : 'Đóng'}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 p-5 text-xs">
          <div className="rounded-lg border border-[#315EFB]/30 bg-[#315EFB]/10 px-3 py-2 text-slate-200">
            Chỉ dịch lại phần lời thoại tiếng Việt từ phụ đề gốc đã có (giữ nguyên 100% timestamp, không quét lại OCR/ASR) và lưu lịch sử Undo để hoàn tác nếu cần.
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between">
              <Label className="mb-0">Model AI dịch thuật</Label>
              <button
                type="button"
                disabled={fetchModelsMut.isPending || isRunning}
                onClick={() => fetchModelsMut.mutate()}
                className="inline-flex items-center gap-1 text-[11px] text-[#7BA0FF] hover:underline disabled:opacity-50"
              >
                <RefreshCw className={`h-3 w-3 ${fetchModelsMut.isPending ? 'animate-spin' : ''}`} />
                Tải thêm model từ API
              </button>
            </div>
            <Select
              value={selectedModel}
              disabled={isRunning}
              onChange={(e) => setSelectedModel(e.target.value)}
            >
              {modelOptions.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label} {m.id === defaultTrModel ? '(Đang dùng)' : ''}
                </option>
              ))}
            </Select>
            {modelOptions.find((m) => m.id === selectedModel)?.notes && (
              <p className="mt-1 text-[11px] text-slate-400">
                {modelOptions.find((m) => m.id === selectedModel)?.notes}
              </p>
            )}
            <p className="mt-1 text-[11px] text-slate-500">
              Khi model đang chọn quá tải hoặc lỗi model (503/timeout/404), hệ thống tự động hạ lần lượt xuống model tiếp theo; nếu hết token/quota (429) sẽ dừng ngay và báo lỗi.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <Label>Phong cách dịch</Label>
              <Select
                value={translationStyle}
                disabled={isRunning}
                onChange={(e) => setTranslationStyle(e.target.value)}
              >
                <option value="natural">Tự nhiên theo ngữ cảnh — Natural Contextual (Mặc định)</option>
                <option value="movie_tv">Phim ảnh / Truyền hình</option>
                <option value="documentary">Phim tài liệu / Thuyết minh</option>
                <option value="educational">Giáo dục / Giảng dạy</option>
                <option value="technical">Kỹ thuật / Chuyên ngành</option>
                <option value="formal">Trang trọng / Hội nghị</option>
                <option value="casual">Thân mật / Đời thường</option>
              </Select>
            </div>

            <div>
              <Label>Phạm vi dịch lại</Label>
              <Select
                value={scope}
                disabled={isRunning}
                onChange={(e) => setScope(e.target.value as 'all' | 'untranslated_or_flagged' | 'selected')}
              >
                <option value="all">Toàn bộ phụ đề ({totalSegmentsCount} câu)</option>
                <option value="untranslated_or_flagged">Chỉ câu thiếu bản dịch / có cảnh báo</option>
                {selectedSegments.length > 0 && (
                  <option value="selected">
                    {selectedSegments.length === 1
                      ? `Chỉ câu đang chọn (#${selectedSegments[0].segment_index})`
                      : `${selectedSegments.length} câu đang chọn`}
                  </option>
                )}
              </Select>
            </div>
          </div>

          <div className="space-y-2 rounded-lg border border-[#232734] bg-[#0E1016] p-3">
            {scope !== 'selected' && (
              <label className="flex cursor-pointer items-center gap-2 text-slate-200">
                <input
                  type="checkbox"
                  checked={preserveManualEdits}
                  disabled={isRunning}
                  onChange={(e) => setPreserveManualEdits(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#315EFB]"
                />
                <span>Giữ nguyên các câu bạn đã tự chỉnh sửa thủ công (edited)</span>
              </label>
            )}
            <label className="flex cursor-pointer items-center gap-2 text-slate-200">
              <input
                type="checkbox"
                checked={saveAsDefault}
                disabled={isRunning}
                onChange={(e) => setSaveAsDefault(e.target.checked)}
                className="h-3.5 w-3.5 accent-[#315EFB]"
              />
              <span>Lưu model này làm model dịch mặc định cho các dự án sau</span>
            </label>
          </div>

          {activeJob && (
            <div className="space-y-1.5 rounded-lg border border-[#232734] bg-[#0B0C10] p-3">
              <div className="flex items-center justify-between text-slate-200">
                <span className="inline-flex items-center gap-1.5">
                  {isRunning && <Loader2 className="h-3.5 w-3.5 animate-spin text-[#7BA0FF]" />}
                  {activeJob.current_step_message}
                </span>
                <span className="font-mono font-semibold text-white">
                  {Math.round(activeJob.progress_percent)}%
                </span>
              </div>
              <ProgressBar value={activeJob.progress_percent} />
            </div>
          )}

          {errorMsg && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-rose-200">
              {errorMsg}
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-[#232734] px-5 py-3.5">
          {isRunning && activeJob ? (
            <Button
              size="sm"
              variant="danger"
              disabled={cancelMut.isPending}
              onClick={() => cancelMut.mutate(activeJob.id)}
            >
              <Square className="h-3.5 w-3.5" />
              {cancelMut.isPending ? 'Đang hủy...' : 'Hủy dịch lại'}
            </Button>
          ) : (
            <>
              <Button size="sm" variant="outline" onClick={onClose}>
                Đóng
              </Button>
              <Button
                size="sm"
                disabled={startMut.isPending || !projectId || totalSegmentsCount === 0}
                onClick={() => startMut.mutate()}
              >
                <Sparkles className="h-3.5 w-3.5" />
                {startMut.isPending ? 'Đang khởi chạy...' : 'Bắt đầu dịch lại'}
              </Button>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
