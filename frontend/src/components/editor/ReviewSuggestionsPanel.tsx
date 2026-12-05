import React, { useMemo, useState } from 'react'
import {
  Check,
  CheckCheck,
  ChevronLeft,
  ChevronRight,
  Edit3,
  ListChecks,
  Sparkles,
  Wand2,
  X,
  XCircle,
} from 'lucide-react'
import { api, SubtitleSegment, SubtitleSuggestion } from '../../lib/api'
import { formatTimecode, issueTypeLabelVi, suggestionStatusLabelVi } from '../../lib/utils'
import { Badge, Button, Input, Modal, Select, Switch, Textarea } from '../ui/primitives'

interface Props {
  projectId: string
  suggestions: SubtitleSuggestion[]
  onApplied: (segments: SubtitleSegment[], notice?: string) => void
  onJumpToSegment: (segmentId: string) => void
  onRefresh: () => void
  openOneByOneSignal?: number
}

function statusBadgeTone(status: string): 'warning' | 'success' | 'danger' | 'accent' | 'neutral' {
  if (status === 'pending') return 'warning'
  if (status === 'accepted') return 'success'
  if (status === 'rejected') return 'neutral'
  if (status === 'manually_edited') return 'accent'
  return 'neutral'
}

export function ReviewSuggestionsPanel({
  projectId,
  suggestions,
  onApplied,
  onJumpToSegment,
  onRefresh,
  openOneByOneSignal = 0,
}: Props) {
  const [statusFilter, setStatusFilter] = useState<'all' | 'pending' | 'accepted' | 'rejected' | 'manually_edited'>('all')
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set())
  const [editingId, setEditingId] = useState<string | null>(null)
  const [manualText, setManualText] = useState('')
  const [useAiShorten, setUseAiShorten] = useState(false)
  const [busy, setBusy] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  // Review One by One wizard state
  const [wizardOpen, setWizardOpen] = useState(false)
  const [wizardIdx, setWizardIdx] = useState(0)
  const [wizardEditing, setWizardEditing] = useState(false)
  const [wizardDraft, setWizardDraft] = useState('')

  React.useEffect(() => {
    if (openOneByOneSignal > 0) {
      setWizardIdx(0)
      setWizardEditing(false)
      setWizardOpen(true)
    }
  }, [openOneByOneSignal])

  const pendingList = useMemo(
    () => suggestions.filter((s) => s.status === 'pending'),
    [suggestions]
  )

  const filtered = useMemo(() => {
    if (statusFilter === 'all') return suggestions
    return suggestions.filter((s) => s.status === statusFilter)
  }, [suggestions, statusFilter])

  const counts = useMemo(() => {
    let pending = 0
    let accepted = 0
    let rejected = 0
    let edited = 0
    for (const s of suggestions) {
      if (s.status === 'pending') pending++
      else if (s.status === 'accepted') accepted++
      else if (s.status === 'rejected') rejected++
      else if (s.status === 'manually_edited') edited++
    }
    return { pending, accepted, rejected, edited }
  }, [suggestions])

  const handleScanLength = async () => {
    setBusy(true)
    setErrorMsg(null)
    try {
      const res = await api.scanSmartLength(projectId, useAiShorten)
      onRefresh()
      if (res.created_count === 0) {
        setErrorMsg('Tất cả phụ đề đều đạt tiêu chuẩn độ dài và tốc độ đọc hiện tại.')
      }
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const handleAccept = async (sg: SubtitleSuggestion) => {
    setBusy(true)
    setErrorMsg(null)
    try {
      const res = await api.acceptSuggestion(sg.id)
      onApplied(res.segments, `Đã chấp nhận đề xuất cho câu #${sg.segment_index ?? ''}`)
      onRefresh()
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const handleReject = async (sg: SubtitleSuggestion) => {
    setBusy(true)
    setErrorMsg(null)
    try {
      const res = await api.rejectSuggestion(sg.id)
      onApplied(res.segments, `Đã từ chối đề xuất cho câu #${sg.segment_index ?? ''}, giữ nguyên bản dịch hiện tại`)
      onRefresh()
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const handleSaveManualEdit = async (sgId: string, textValue: string) => {
    setBusy(true)
    setErrorMsg(null)
    try {
      const res = await api.manualEditSuggestion(sgId, textValue)
      setEditingId(null)
      setWizardEditing(false)
      onApplied(res.segments, 'Đã lưu chỉnh sửa thủ công')
      onRefresh()
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const handleBatch = async (action: 'accept_all' | 'reject_all' | 'accept_selected' | 'reject_selected') => {
    setBusy(true)
    setErrorMsg(null)
    try {
      const res = await api.batchSuggestions(
        projectId,
        action,
        action === 'accept_selected' || action === 'reject_selected' ? Array.from(selectedIds) : []
      )
      setSelectedIds(new Set())
      onApplied(res.segments, `Đã xử lý ${res.affected_count} đề xuất`)
      onRefresh()
    } catch (err) {
      setErrorMsg((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const currentWizardItem = pendingList[wizardIdx] || null

  return (
    <div className="flex h-full flex-col">
      {/* Toolbar */}
      <div className="space-y-3 border-b border-[#232734] bg-[#12141B] px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <Badge tone="warning">Chờ duyệt: {counts.pending}</Badge>
            <Badge tone="success">Chấp nhận: {counts.accepted}</Badge>
            <Badge tone="neutral">Từ chối: {counts.rejected}</Badge>
            <Badge tone="accent">Tự sửa: {counts.edited}</Badge>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1.5 text-xs text-slate-300">
              <Switch checked={useAiShorten} onChange={setUseAiShorten} />
              <span>AI rút gọn nếu CPS cao</span>
            </div>
            <Button size="sm" variant="secondary" onClick={handleScanLength} disabled={busy}>
              <Wand2 className="h-3.5 w-3.5" />
              Quét phụ đề quá dài
            </Button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <Button
              size="sm"
              onClick={() => handleBatch('accept_all')}
              disabled={busy || counts.pending === 0}
            >
              <CheckCheck className="h-3.5 w-3.5" />
              Accept All ({counts.pending})
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={() => handleBatch('reject_all')}
              disabled={busy || counts.pending === 0}
            >
              <XCircle className="h-3.5 w-3.5" />
              Reject All
            </Button>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => handleBatch('accept_selected')}
              disabled={busy || selectedIds.size === 0}
            >
              <Check className="h-3.5 w-3.5" />
              Accept Selected ({selectedIds.size})
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={() => handleBatch('reject_selected')}
              disabled={busy || selectedIds.size === 0}
            >
              <X className="h-3.5 w-3.5" />
              Reject Selected ({selectedIds.size})
            </Button>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => {
                setWizardIdx(0)
                setWizardEditing(false)
                setWizardOpen(true)
              }}
              disabled={counts.pending === 0}
            >
              <ListChecks className="h-3.5 w-3.5" />
              Review One by One
            </Button>
          </div>

          <Select
            className="h-8 w-44 text-xs"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as any)}
          >
            <option value="all">Tất cả ({suggestions.length})</option>
            <option value="pending">Pending ({counts.pending})</option>
            <option value="accepted">Accepted ({counts.accepted})</option>
            <option value="rejected">Rejected ({counts.rejected})</option>
            <option value="manually_edited">Manually Edited ({counts.edited})</option>
          </Select>
        </div>

        {errorMsg && (
          <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Suggestion List */}
      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {filtered.length === 0 && (
          <div className="rounded-xl border border-[#232734] bg-[#12141B] p-8 text-center text-sm text-slate-400">
            Chưa có đề xuất nào trong bộ lọc này. Bạn có thể nhấn <strong>Quét phụ đề quá dài</strong> để kiểm tra tự xuống dòng / tách câu.
          </div>
        )}

        {filtered.map((sg) => {
          const isPending = sg.status === 'pending'
          const isEditing = editingId === sg.id
          return (
            <div
              key={sg.id}
              className="space-y-2.5 rounded-xl border border-[#232734] bg-[#12141B] p-4 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  {isPending && (
                    <input
                      type="checkbox"
                      checked={selectedIds.has(sg.id)}
                      onChange={(e) => {
                        setSelectedIds((prev) => {
                          const next = new Set(prev)
                          if (e.target.checked) next.add(sg.id)
                          else next.delete(sg.id)
                          return next
                        })
                      }}
                    />
                  )}
                  <button
                    type="button"
                    onClick={() => onJumpToSegment(sg.segment_id)}
                    className="font-mono font-semibold text-[#7BA0FF] hover:underline"
                  >
                    Câu #{sg.segment_index ?? '—'}
                  </button>
                  {sg.start_seconds != null && sg.end_seconds != null && (
                    <span className="font-mono text-slate-400">
                      {formatTimecode(sg.start_seconds)} → {formatTimecode(sg.end_seconds)}
                    </span>
                  )}
                  <Badge tone={sg.severity === 'error' ? 'danger' : 'warning'}>
                    {issueTypeLabelVi(sg.issue_type)} ({sg.issue_type})
                  </Badge>
                  <Badge tone="neutral">{sg.source_provider}</Badge>
                </div>
                <Badge tone={statusBadgeTone(sg.status)}>{suggestionStatusLabelVi(sg.status)}</Badge>
              </div>

              <div className="rounded-lg border border-[#232734] bg-[#0E1016] px-3 py-2 text-slate-300">
                <span className="font-semibold text-slate-400">Lý do đề xuất: </span>
                {sg.reason}
              </div>

              <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
                <div className="rounded-lg border border-[#232734] bg-[#0B0C10] p-2.5">
                  <div className="mb-1 text-[11px] font-medium text-slate-500">Nội dung gốc</div>
                  <div className="whitespace-pre-wrap text-slate-200">{sg.original_text_snapshot || '—'}</div>
                </div>
                <div className="rounded-lg border border-[#232734] bg-[#0B0C10] p-2.5">
                  <div className="mb-1 text-[11px] font-medium text-slate-500">Bản dịch hiện tại</div>
                  <div className="whitespace-pre-wrap text-slate-200">{sg.current_translation_snapshot || '—'}</div>
                </div>
                <div className="rounded-lg border border-[#315EFB]/35 bg-[#315EFB]/5 p-2.5">
                  <div className="mb-1 text-[11px] font-medium text-[#7BA0FF]">
                    {sg.action_kind === 'split_segment'
                      ? `Đề xuất tách thành ${sg.proposed_splits.length} câu`
                      : 'Bản dịch đề xuất'}
                  </div>
                  {sg.action_kind === 'split_segment' && sg.proposed_splits.length > 0 ? (
                    <div className="space-y-1.5">
                      {sg.proposed_splits.map((sp, idx) => (
                        <div key={idx} className="rounded border border-[#232734] bg-[#0E1016] p-1.5">
                          <div className="flex justify-between font-mono text-[10px] text-slate-400">
                            <span>
                              {formatTimecode(sp.start_seconds)} → {formatTimecode(sp.end_seconds)}
                            </span>
                            {sp.cps !== undefined && <span>{sp.cps} CPS</span>}
                          </div>
                          <div className="mt-0.5 whitespace-pre-wrap text-white">{sp.translated_text}</div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="whitespace-pre-wrap text-white">
                      {sg.suggested_translation || '(Không có thay đổi text — cảnh báo kiểm tra thủ công)'}
                    </div>
                  )}
                </div>
              </div>

              {isEditing ? (
                <div className="space-y-2 rounded-lg border border-[#315EFB]/40 bg-[#0E1016] p-3">
                  <Textarea
                    rows={2}
                    value={manualText}
                    onChange={(e) => setManualText(e.target.value)}
                    placeholder="Nhập bản dịch tiếng Việt tự chỉnh sửa..."
                  />
                  <div className="flex justify-end gap-2">
                    <Button size="sm" variant="ghost" onClick={() => setEditingId(null)}>
                      Hủy
                    </Button>
                    <Button size="sm" disabled={busy} onClick={() => handleSaveManualEdit(sg.id, manualText)}>
                      Lưu chỉnh sửa thủ công
                    </Button>
                  </div>
                </div>
              ) : isPending ? (
                <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
                  <Button
                    size="sm"
                    onClick={() => handleAccept(sg)}
                    disabled={busy || (!sg.suggested_translation && sg.proposed_splits.length === 0)}
                  >
                    <Check className="h-3.5 w-3.5" />
                    Accept (Chấp nhận)
                  </Button>
                  <Button size="sm" variant="outline" onClick={() => handleReject(sg)} disabled={busy}>
                    <X className="h-3.5 w-3.5" />
                    Reject (Từ chối)
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={busy}
                    onClick={() => {
                      setEditingId(sg.id)
                      setManualText(sg.suggested_translation || sg.current_translation_snapshot)
                    }}
                  >
                    <Edit3 className="h-3.5 w-3.5" />
                    Edit manually (Tự sửa)
                  </Button>
                </div>
              ) : (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#232734] bg-[#0B0C10] px-3 py-2 text-[11px]">
                  <span className="text-slate-400">
                    Trạng thái: <strong className="text-white">{suggestionStatusLabelVi(sg.status)}</strong>
                    {sg.resolved_text ? ` — "${sg.resolved_text}"` : ''}
                  </span>
                  <Badge tone={statusBadgeTone(sg.status)}>{suggestionStatusLabelVi(sg.status)}</Badge>
                </div>
              )}
            </div>
          )
        })}
      </div>

      {/* Review One by One Modal */}
      <Modal
        open={wizardOpen}
        onClose={() => setWizardOpen(false)}
        title={`Duyệt từng đề xuất (${pendingList.length > 0 ? wizardIdx + 1 : 0} / ${pendingList.length})`}
        maxWidth="max-w-2xl"
      >
        {!currentWizardItem ? (
          <div className="space-y-3 py-4 text-center text-sm text-slate-300">
            <Sparkles className="mx-auto h-8 w-8 text-emerald-400" />
            <p>Tuyệt vời! Đã duyệt hết tất cả đề xuất chờ xử lý.</p>
            <Button onClick={() => setWizardOpen(false)}>Đóng</Button>
          </div>
        ) : (
          <div className="space-y-4 text-xs">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="font-mono font-semibold text-[#7BA0FF]">
                  Câu #{currentWizardItem.segment_index ?? '—'}
                </span>
                <Badge tone="warning">{issueTypeLabelVi(currentWizardItem.issue_type)}</Badge>
              </div>
              <div className="flex items-center gap-1">
                <Button
                  size="sm"
                  variant="outline"
                  disabled={wizardIdx <= 0}
                  onClick={() => {
                    setWizardEditing(false)
                    setWizardIdx((i) => Math.max(0, i - 1))
                  }}
                >
                  <ChevronLeft className="h-3.5 w-3.5" /> Trước
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  disabled={wizardIdx >= pendingList.length - 1}
                  onClick={() => {
                    setWizardEditing(false)
                    setWizardIdx((i) => Math.min(pendingList.length - 1, i + 1))
                  }}
                >
                  Sau <ChevronRight className="h-3.5 w-3.5" />
                </Button>
              </div>
            </div>

            <div className="rounded-lg border border-[#232734] bg-[#0E1016] p-3 text-slate-300">
              <strong>Lý do: </strong>
              {currentWizardItem.reason}
            </div>

            <div className="space-y-2">
              <div className="rounded-lg border border-[#232734] bg-[#0B0C10] p-3">
                <div className="mb-1 text-[11px] text-slate-500">Nội dung gốc</div>
                <div className="text-sm text-slate-200">{currentWizardItem.original_text_snapshot}</div>
              </div>
              <div className="rounded-lg border border-[#232734] bg-[#0B0C10] p-3">
                <div className="mb-1 text-[11px] text-slate-500">Bản dịch hiện tại</div>
                <div className="text-sm text-slate-200">{currentWizardItem.current_translation_snapshot}</div>
              </div>
              <div className="rounded-lg border border-[#315EFB]/40 bg-[#315EFB]/10 p-3">
                <div className="mb-1 text-[11px] text-[#7BA0FF]">Đề xuất chỉnh sửa</div>
                {currentWizardItem.action_kind === 'split_segment' ? (
                  <div className="space-y-1.5">
                    {currentWizardItem.proposed_splits.map((sp, i) => (
                      <div key={i} className="rounded bg-[#0E1016] p-2 text-sm text-white">
                        <div className="font-mono text-[10px] text-slate-400">
                          {formatTimecode(sp.start_seconds)} → {formatTimecode(sp.end_seconds)} ({sp.cps} CPS)
                        </div>
                        {sp.translated_text}
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-sm text-white">
                    {currentWizardItem.suggested_translation || '(Không có text đề xuất)'}
                  </div>
                )}
              </div>
            </div>

            {wizardEditing && (
              <div className="space-y-2">
                <Textarea rows={3} value={wizardDraft} onChange={(e) => setWizardDraft(e.target.value)} />
                <div className="flex justify-end gap-2">
                  <Button size="sm" variant="ghost" onClick={() => setWizardEditing(false)}>
                    Hủy
                  </Button>
                  <Button
                    size="sm"
                    disabled={busy}
                    onClick={async () => {
                      await handleSaveManualEdit(currentWizardItem.id, wizardDraft)
                      setWizardIdx((i) => Math.min(Math.max(0, pendingList.length - 2), i))
                    }}
                  >
                    Lưu &amp; Câu tiếp
                  </Button>
                </div>
              </div>
            )}

            <div className="flex flex-wrap justify-end gap-2 border-t border-[#232734] pt-3">
              <Button
                onClick={async () => {
                  await handleAccept(currentWizardItem)
                  setWizardIdx((i) => Math.min(Math.max(0, pendingList.length - 2), i))
                }}
                disabled={busy || (!currentWizardItem.suggested_translation && currentWizardItem.proposed_splits.length === 0)}
              >
                <Check className="h-3.5 w-3.5" /> Accept
              </Button>
              <Button
                variant="outline"
                onClick={async () => {
                  await handleReject(currentWizardItem)
                  setWizardIdx((i) => Math.min(Math.max(0, pendingList.length - 2), i))
                }}
                disabled={busy}
              >
                <X className="h-3.5 w-3.5" /> Reject
              </Button>
              <Button
                variant="secondary"
                onClick={() => {
                  setWizardDraft(
                    currentWizardItem.suggested_translation || currentWizardItem.current_translation_snapshot
                  )
                  setWizardEditing(true)
                }}
              >
                <Edit3 className="h-3.5 w-3.5" /> Edit manually
              </Button>
            </div>
          </div>
        )}
      </Modal>
    </div>
  )
}
