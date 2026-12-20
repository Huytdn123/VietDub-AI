import React, { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CheckCircle2, KeyRound, RefreshCw, Shield, XCircle } from 'lucide-react'
import { api } from '../lib/api'
import { Badge, Button, Card, CardContent, CardHeader, CardTitle, Input, Label, Select } from '../components/ui/primitives'

export function ProvidersPage() {
  const qc = useQueryClient()
  const { data: status, isLoading } = useQuery({
    queryKey: ['providers-status'],
    queryFn: () => api.getProvidersStatus(),
  })

  const [apiKeyInput, setApiKeyInput] = useState('')
  const [txModel, setTxModel] = useState('gemini-3.5-transcribe')
  const [trModel, setTrModel] = useState('gemini-4-helium')

  const [liveGeminiModels, setLiveGeminiModels] = useState<Array<{ id: string; display_name: string }>>([])

  const [geminiTestRes, setGeminiTestRes] = useState<any>(null)
  const [feedback, setFeedback] = useState<string | null>(null)

  useEffect(() => {
    if (!status) return
    setTxModel(status.gemini?.transcription_model || 'gemini-3.5-transcribe')
    setTrModel(status.gemini?.translation_model || 'gemini-4-helium')
  }, [status])

  const saveMut = useMutation({
    mutationFn: (payload: Record<string, unknown>) => api.saveProviderSettings(payload),
    onSuccess: () => {
      setApiKeyInput('')
      setFeedback('Đã lưu cấu hình Nhà cung cấp AI an toàn.')
      qc.invalidateQueries({ queryKey: ['providers-status'] })
      qc.invalidateQueries({ queryKey: ['health'] })
    },
    onError: (err) => setFeedback(`Lỗi: ${(err as Error).message}`),
  })

  const testGeminiMut = useMutation({
    mutationFn: () =>
      api.testGemini({
        api_key: apiKeyInput.trim() || undefined,
        model: trModel,
      }),
    onSuccess: (res) => setGeminiTestRes(res),
  })

  const fetchModelsMut = useMutation({
    mutationFn: () => api.fetchGeminiModels({ api_key: apiKeyInput.trim() || undefined }),
    onSuccess: (res) => {
      setLiveGeminiModels(res.models || [])
      setFeedback(`Đã tải ${res.models?.length || 0} model trực tiếp từ Gemini Developer API.`)
    },
    onError: (err) => setFeedback(`Không thể tải danh sách model: ${(err as Error).message}`),
  })

  const curatedModels: Array<{ id: string; label: string; roles: string[]; notes: string }> =
    status?.gemini?.curated_models || []

  const txModelIds = Array.from(
    new Set([
      ...curatedModels.filter((m) => m.roles.includes('transcription')).map((m) => m.id),
      ...liveGeminiModels.map((m) => m.id),
      txModel,
    ].filter(Boolean))
  )

  const trModelIds = Array.from(
    new Set([
      ...curatedModels.filter((m) => m.roles.includes('translation')).map((m) => m.id),
      ...liveGeminiModels.map((m) => m.id),
      trModel,
    ].filter(Boolean))
  )

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-white">Nhà cung cấp AI (Gemini API)</h1>
        <p className="mt-1 text-sm text-slate-400">
          Cấu hình Google Gemini Developer API cho nhận diện giọng nói và dịch thuật phụ đề trực tiếp (không qua bước kiểm duyệt lại).
        </p>
      </div>

      {feedback && (
        <div className="rounded-lg border border-[#315EFB]/40 bg-[#315EFB]/10 px-4 py-3 text-sm text-slate-100">
          {feedback}
        </div>
      )}

      {isLoading ? (
        <Card><CardContent className="text-sm text-slate-400">Đang tải trạng thái...</CardContent></Card>
      ) : (
        <>
          {/* Gemini API Card */}
          <Card>
            <CardHeader className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <KeyRound className="h-4 w-4 text-[#7BA0FF]" />
                <CardTitle>Google Gemini Developer API (Primary Provider)</CardTitle>
              </div>
              {status?.gemini?.key_status?.configured ? (
                <Badge tone="success">
                  Đã lưu ({status.gemini.key_status.masked_key}) • {status.gemini.key_status.storage_backend}
                </Badge>
              ) : (
                <Badge tone="warning">Chưa cấu hình API Key</Badge>
              )}
            </CardHeader>

            <CardContent className="space-y-4">
              <div className="rounded-lg border border-[#232734] bg-[#0E1016] p-3 text-xs text-slate-400 flex items-center gap-2">
                <Shield className="h-4 w-4 shrink-0 text-emerald-400" />
                <span>
                  API Key được lưu trong Windows Credential Manager / Windows DPAPI mã hóa, không bao giờ lưu dạng văn bản thuần trong SQLite hoặc hiển thị lại key đầy đủ.
                </span>
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div>
                  <Label>Nhập Gemini API Key mới (để trống nếu giữ nguyên key hiện tại)</Label>
                  <Input
                    type="password"
                    autoComplete="off"
                    placeholder="AIza..."
                    value={apiKeyInput}
                    onChange={(e) => setApiKeyInput(e.target.value)}
                  />
                </div>
                <div className="flex items-end gap-2">
                  <Button variant="secondary" onClick={() => testGeminiMut.mutate()} disabled={testGeminiMut.isPending}>
                    {testGeminiMut.isPending ? 'Đang kiểm tra...' : 'Kiểm tra kết nối'}
                  </Button>
                  <Button variant="outline" onClick={() => fetchModelsMut.mutate()} disabled={fetchModelsMut.isPending}>
                    <RefreshCw className="h-3.5 w-3.5" />
                    Tải model từ API
                  </Button>
                  {status?.gemini?.key_status?.configured && (
                    <Button
                      variant="danger"
                      onClick={() => {
                        if (window.confirm('Xóa Gemini API key đã lưu?')) {
                          saveMut.mutate({ clear_gemini_api_key: true })
                        }
                      }}
                    >
                      Xóa Key
                    </Button>
                  )}
                </div>
              </div>

              {geminiTestRes && (
                <div
                  className={`flex items-start gap-2 rounded-lg border p-3 text-xs ${
                    geminiTestRes.ok
                      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                      : 'border-rose-500/30 bg-rose-500/10 text-rose-200'
                  }`}
                >
                  {geminiTestRes.ok ? <CheckCircle2 className="h-4 w-4 shrink-0" /> : <XCircle className="h-4 w-4 shrink-0" />}
                  <div>
                    <div className="font-medium">{geminiTestRes.message}</div>
                    {geminiTestRes.details?.response_preview && (
                      <div className="mt-1 text-slate-300">Phản hồi: {geminiTestRes.details.response_preview}</div>
                    )}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div>
                  <Label>Model Nhận diện giọng nói (Transcription)</Label>
                  <Select value={txModel} onChange={(e) => setTxModel(e.target.value)}>
                    {txModelIds.map((id) => (
                      <option key={`tx-${id}`} value={id}>{id}</option>
                    ))}
                  </Select>
                </div>
                <div>
                  <Label>Model Dịch thuật trực tiếp (Translation — ưu tiên gemini-4-helium)</Label>
                  <Select value={trModel} onChange={(e) => setTrModel(e.target.value)}>
                    {trModelIds.map((id) => {
                      const info = curatedModels.find((m) => m.id === id)
                      return (
                        <option key={`tr-${id}`} value={id}>
                          {info ? info.label : id}
                        </option>
                      )
                    })}
                  </Select>
                  <p className="mt-1 text-[11px] text-slate-400">
                    Nếu model đang chọn quá tải hoặc lỗi model (503/timeout/404), hệ thống tự động hạ lần lượt xuống các model bên dưới theo đúng thứ tự danh sách; nếu hết token/quota (429) sẽ dừng ngay để báo lỗi.
                  </p>
                </div>
              </div>

              <div className="space-y-1.5 rounded-lg border border-[#232734] bg-[#0E1016] p-3 text-xs text-slate-400">
                <div className="font-medium text-slate-300">Thứ tự ưu tiên & dự phòng dịch thuật:</div>
                {curatedModels.map((m) => {
                  const trRank = curatedModels
                    .filter((item) => item.roles.includes('translation'))
                    .findIndex((item) => item.id === m.id)
                  return (
                    <div key={m.id}>
                      {trRank >= 0 && (
                        <span className="mr-1.5 inline-flex h-4 w-4 items-center justify-center rounded bg-[#315EFB]/20 text-[10px] font-semibold text-[#7BA0FF]">
                          {trRank + 1}
                        </span>
                      )}
                      <code className="text-[#7BA0FF]">{m.id}</code>: {m.notes}
                    </div>
                  )
                })}
              </div>
            </CardContent>
          </Card>

          <div className="flex justify-end">
            <Button
              size="lg"
              disabled={saveMut.isPending}
              onClick={() =>
                saveMut.mutate({
                  ...(apiKeyInput.trim() ? { gemini_api_key: apiKeyInput.trim() } : {}),
                  gemini_transcription_model: txModel,
                  gemini_translation_model: trModel,
                })
              }
            >
              {saveMut.isPending ? 'Đang lưu...' : 'Lưu toàn bộ cấu hình AI'}
            </Button>
          </div>
        </>
      )}
    </div>
  )
}
