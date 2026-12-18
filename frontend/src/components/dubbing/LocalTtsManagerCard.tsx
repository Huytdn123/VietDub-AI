import React, { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  HardDrive,
  Pause,
  Play,
  Power,
  RefreshCw,
  Settings2,
  Square,
  Trash2,
  Wrench,
} from 'lucide-react'
import { api } from '../../lib/api'
import { Badge, Button, Card, CardContent, CardHeader, CardTitle, ProgressBar, Select } from '../ui/primitives'

interface Props {
  workerStatus: any
  enginesData: any
  envData: any
  activeProvider: string
  activePrecision: string
  projectCacheStats?: { file_count?: number; total_mb?: number }
  onClearProjectCache?: () => Promise<void> | void
  onRefresh: () => void
}

const STATE_TONE: Record<string, 'neutral' | 'accent' | 'success' | 'warning' | 'danger'> = {
  READY: 'success',
  BUSY: 'accent',
  LOADING_MODEL: 'accent',
  STARTING: 'warning',
  PAUSED: 'warning',
  ERROR: 'danger',
  STOPPED: 'neutral',
}

export function LocalTtsManagerCard({
  workerStatus,
  enginesData,
  envData,
  activeProvider,
  activePrecision,
  projectCacheStats,
  onClearProjectCache,
  onRefresh,
}: Props) {
  const qc = useQueryClient()
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [feedback, setFeedback] = useState<{ ok: boolean; msg: string; previewUrl?: string } | null>(null)

  const state = workerStatus?.state || 'STOPPED'
  const pkgs = workerStatus?.packages || {}
  const cache = workerStatus?.model_cache || {}
  const engines = enginesData?.engines || []
  const currentEngineMeta = engines.find((e: any) => e.engine_id === activeProvider)

  const runAction = useMutation({
    mutationFn: async (fn: () => Promise<any>) => fn(),
    onSuccess: (res) => {
      if (res?.message) {
        setFeedback({ ok: res.ok !== false, msg: res.message, previewUrl: res.preview_url })
      }
      qc.invalidateQueries({ queryKey: ['dubbing-worker-status'] })
      qc.invalidateQueries({ queryKey: ['dubbing-engines-status'] })
      qc.invalidateQueries({ queryKey: ['dubbing-engines'] })
      onRefresh()
    },
    onError: (err: any) => {
      setFeedback({ ok: false, msg: err?.message || 'Thao tác thất bại.' })
    },
  })

  const isVenvReady = Boolean(pkgs.venv_ready && pkgs[activeProvider])
  const isModelCachedOnDisk =
    activePrecision === 'fp32'
      ? Boolean(cache.vieneu_fp32_cached)
      : Boolean(cache.vieneu_int8_cached)

  const quantLabel = activePrecision.toUpperCase()
  const loadedEngine = workerStatus?.loaded_engine || null
  const loadedPrecision = workerStatus?.loaded_precision ? String(workerStatus.loaded_precision).toUpperCase() : ''

  const ramPct = Number(workerStatus?.system_ram_used_percent || 0)
  const availRam = Number(workerStatus?.system_ram_available_mb || 0)
  const totalRam = Number(workerStatus?.system_ram_total_mb || 0)
  const usedRam = Math.max(0, totalRam - availRam)
  const avx2Supported = envData?.cpu?.avx2_supported

  return (
    <Card>
      <CardHeader className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <Cpu className="h-4 w-4 text-[#7BA0FF]" />
          <CardTitle>1. Local TTS Status (CPU-Only)</CardTitle>
          <Badge tone={STATE_TONE[state] || 'neutral'}>Worker: {state}</Badge>
          {loadedEngine ? (
            <Badge tone="success">
              Model trong RAM: {loadedEngine} ({loadedPrecision})
            </Badge>
          ) : (
            <Badge tone="neutral">Model trong RAM: Chưa nạp</Badge>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <Button
            size="sm"
            variant="outline"
            onClick={() => setAdvancedOpen((v) => !v)}
            aria-expanded={advancedOpen}
          >
            <Settings2 className="h-3.5 w-3.5" />
            Cài đặt nâng cao
            {advancedOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          </Button>
          <Button size="sm" variant="outline" onClick={onRefresh} title="Làm mới thông số">
            <RefreshCw className="h-3.5 w-3.5" />
          </Button>
        </div>
      </CardHeader>

      <CardContent className="space-y-4 text-xs">
        {workerStatus?.memory_warning && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-amber-200">
            <div className="flex items-start gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
              <div>{workerStatus.memory_warning}</div>
            </div>
            {state === 'PAUSED' && (
              <Button
                size="sm"
                variant="primary"
                disabled={runAction.isPending}
                onClick={() => runAction.mutate(() => api.resumeDubbingWorker())}
              >
                <Play className="h-3.5 w-3.5" /> Tiếp tục Worker
              </Button>
            )}
          </div>
        )}

        {workerStatus?.last_error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-rose-200">
            Lỗi worker: {workerStatus.last_error}
          </div>
        )}

        {feedback && (
          <div
            className={`space-y-2 rounded-lg border p-3 ${
              feedback.ok
                ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-200'
                : 'border-rose-500/35 bg-rose-500/10 text-rose-200'
            }`}
          >
            <div>{feedback.msg}</div>
            {feedback.previewUrl && <audio controls src={feedback.previewUrl} className="h-8 w-full" />}
          </div>
        )}

        {/* Essential Status Grid */}
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <div className="rounded-lg border border-[#232734] bg-[#0B0C10] p-3 space-y-1.5">
            <div className="text-[11px] text-slate-400">Engine &amp; Quantization</div>
            <div className="font-semibold text-white">
              {currentEngineMeta?.display_name || activeProvider} · {quantLabel}
            </div>
            <div className="flex flex-wrap gap-1.5 pt-0.5">
              <Badge tone={isModelCachedOnDisk ? 'success' : 'warning'}>
                {isModelCachedOnDisk ? 'Weights trên đĩa: Đã có' : 'Weights trên đĩa: Chưa tải'}
              </Badge>
              <Badge tone={avx2Supported ? 'success' : 'neutral'}>
                AVX2: {avx2Supported === true ? 'Có' : avx2Supported === false ? 'Không' : '—'}
              </Badge>
            </div>
          </div>

          <div className="rounded-lg border border-[#232734] bg-[#0B0C10] p-3 space-y-1.5">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <span>RAM hệ thống / Worker RSS</span>
              <span className="font-mono tabular-nums text-slate-200">{ramPct.toFixed(0)}%</span>
            </div>
            <ProgressBar value={ramPct} />
            <div className="font-mono text-[11px] text-slate-300 tabular-nums">
              Còn trống: {availRam.toFixed(0)} / {totalRam.toFixed(0)} MB (Đang dùng {usedRam.toFixed(0)} MB)
            </div>
            <div className="font-mono text-[11px] text-[#7BA0FF] tabular-nums">
              RAM Worker (RSS): {Number(workerStatus?.worker_rss_mb || 0).toFixed(1)} MB
            </div>
          </div>

          <div className="rounded-lg border border-[#232734] bg-[#0B0C10] p-3 space-y-1.5">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
              <Activity className="h-3.5 w-3.5 text-[#7BA0FF]" /> CPU Usage
            </div>
            <div className="font-mono text-sm font-semibold text-white tabular-nums">
              Hệ thống: {workerStatus?.system_cpu_percent ?? '—'}% · Worker: {workerStatus?.worker_cpu_percent ?? 0}%
            </div>
            <div className="text-[11px] text-slate-400">
              Đơn mô hình (RAM-safe) · Concurrency: {workerStatus?.concurrency || 1}
            </div>
          </div>
        </div>

        {state === 'LOADING_MODEL' && (
          <div className="space-y-1 rounded-lg border border-[#315EFB]/35 bg-[#315EFB]/10 p-3">
            <div className="flex justify-between text-[#9BB7FF]">
              <span>{workerStatus?.loading_message || 'Đang nạp model Local TTS...'}</span>
              <span>{Number(workerStatus?.loading_progress || 0).toFixed(0)}%</span>
            </div>
            <ProgressBar value={Number(workerStatus?.loading_progress || 0)} />
          </div>
        )}

        {/* Primary Model Memory Controls */}
        <div className="flex flex-wrap items-center gap-2">
          {state === 'PAUSED' && (
            <Button
              size="sm"
              variant="primary"
              disabled={runAction.isPending}
              onClick={() => runAction.mutate(() => api.resumeDubbingWorker())}
            >
              <Play className="h-3.5 w-3.5" /> Tiếp tục Worker
            </Button>
          )}
          {!isVenvReady || !isModelCachedOnDisk ? (
            <Button
              size="sm"
              variant="secondary"
              disabled={runAction.isPending}
              onClick={() =>
                runAction.mutate(() =>
                  api.installDubbingEngine(activeProvider, {
                    precision: activePrecision === 'fp32' ? 'fp32' : 'int8',
                    download_model: true,
                  })
                )
              }
            >
              <Download className="h-3.5 w-3.5" />
              Cài &amp; Tải model {activeProvider}
            </Button>
          ) : (
            <Button
              size="sm"
              variant="secondary"
              disabled={runAction.isPending}
              onClick={() =>
                runAction.mutate(() =>
                  api.loadDubbingModel({
                    engine_id: 'vieneu',
                    precision: activePrecision === 'fp32' ? 'fp32' : 'int8',
                  })
                )
              }
            >
              <Power className="h-3.5 w-3.5" />
              {loadedEngine === activeProvider && loadedPrecision.toLowerCase() === quantLabel.toLowerCase()
                ? 'Nạp lại model vào RAM'
                : 'Tải model lên RAM'}
            </Button>
          )}

          {loadedEngine && (
            <Button
              size="sm"
              variant="outline"
              disabled={runAction.isPending}
              title="Giải phóng model khỏi RAM Worker (giữ nguyên weights trên đĩa)"
              onClick={() => runAction.mutate(() => api.unloadDubbingModel())}
            >
              <Trash2 className="h-3.5 w-3.5" /> Giải phóng RAM
            </Button>
          )}
        </div>

        {/* Collapsible Advanced Settings */}
        {advancedOpen && (
          <div className="space-y-4 rounded-xl border border-[#232734] bg-[#0B0C10] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232734] pb-2.5">
              <span className="font-semibold text-slate-200">Cài đặt nâng cao &amp; Chẩn đoán</span>
              <span className="font-mono text-[11px] text-slate-400">
                {workerStatus?.cpu_threads || 4} CPU threads · Concurrency {workerStatus?.concurrency || 1}
                {workerStatus?.pid ? ` · Worker PID ${workerStatus.pid}` : ''}
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <div className="space-y-2">
                <div className="text-[11px] font-medium text-slate-300">Cấu hình hiệu năng CPU</div>
                <Select
                  className="h-8 w-full text-xs"
                  value={workerStatus?.resource_profile || 'balanced'}
                  onChange={(e) =>
                    runAction.mutate(() =>
                      api.updateDubbingWorkerProfile({ resource_profile: e.target.value })
                    )
                  }
                >
                  <option value="eco">Eco (2 threads · Ít tải CPU)</option>
                  <option value="balanced">Balanced (4 threads · Mặc định)</option>
                  <option value="performance">Performance (8 threads · Tối đa tốc độ)</option>
                </Select>
                <div className="text-[11px] text-slate-400">
                  Ngưỡng cảnh báo RAM thấp: {workerStatus?.ram_pause_threshold_mb || 2048} MB · Hàng đợi: {workerStatus?.queue_depth ?? 0}/{workerStatus?.max_queue_depth ?? 1}
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-[11px] font-medium text-slate-300 flex items-center gap-1.5">
                  <HardDrive className="h-3.5 w-3.5 text-[#7BA0FF]" /> Cache Weights (Ổ đĩa) &amp; Audio Cache
                </div>
                <div className="font-mono text-[11px] text-slate-200 tabular-nums">
                  Model Cache — VieNeu: {Number(cache.vieneu_cache_mb || 0).toFixed(0)} MB
                </div>
                <div className="truncate text-[11px] text-slate-500" title={workerStatus?.models_cache_dir}>
                  Đường dẫn Model Cache: {workerStatus?.models_cache_dir}
                </div>
                {projectCacheStats && (
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                    <span className="font-mono text-[11px] text-slate-300">
                      TTS Audio Cache (Dự án): {projectCacheStats.file_count || 0} file WAV ({projectCacheStats.total_mb || 0} MB)
                    </span>
                    {onClearProjectCache && (
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={onClearProjectCache}
                      >
                        <Trash2 className="h-3 w-3" /> Xóa Audio Cache
                      </Button>
                    )}
                  </div>
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-[#232734]">
              <Button
                size="sm"
                variant="outline"
                disabled={runAction.isPending}
                onClick={() =>
                  runAction.mutate(() =>
                    api.installDubbingEngine(activeProvider, {
                      precision: activePrecision === 'fp32' ? 'fp32' : 'int8',
                      download_model: true,
                    })
                  )
                }
              >
                <Download className="h-3.5 w-3.5" /> Kiểm tra cấu hình/model
              </Button>

              <Button
                size="sm"
                variant="outline"
                disabled={runAction.isPending || !isVenvReady}
                onClick={() => runAction.mutate(() => api.testDubbingEngine(activeProvider))}
              >
                <Wrench className="h-3.5 w-3.5" /> Kiểm tra Engine ({activeProvider})
              </Button>

              {state === 'STOPPED' || state === 'ERROR' ? (
                <Button
                  size="sm"
                  variant="outline"
                  disabled={runAction.isPending || !isVenvReady}
                  onClick={() => runAction.mutate(() => api.startDubbingWorker())}
                >
                  <Play className="h-3.5 w-3.5" /> Khởi động Worker
                </Button>
              ) : (
                <Button
                  size="sm"
                  variant="outline"
                  disabled={runAction.isPending}
                  onClick={() => runAction.mutate(() => api.stopDubbingWorker())}
                >
                  <Square className="h-3.5 w-3.5" /> Dừng Worker
                </Button>
              )}

              {state === 'PAUSED' ? (
                <Button
                  size="sm"
                  variant="primary"
                  disabled={runAction.isPending}
                  onClick={() => runAction.mutate(() => api.resumeDubbingWorker())}
                >
                  <Play className="h-3.5 w-3.5" /> Tiếp tục Worker
                </Button>
              ) : (
                state !== 'STOPPED' && (
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={runAction.isPending}
                    onClick={() => runAction.mutate(() => api.pauseDubbingWorker())}
                  >
                    <Pause className="h-3.5 w-3.5" /> Tạm dừng Worker
                  </Button>
                )
              )}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
