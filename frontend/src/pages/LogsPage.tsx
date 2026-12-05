import React, { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { RefreshCw, Trash2 } from 'lucide-react'
import { api } from '../lib/api'
import { formatRelativeDate } from '../lib/utils'
import { Badge, Button, Card, CardContent, CardHeader, CardTitle, Select } from '../components/ui/primitives'

export function LogsPage() {
  const qc = useQueryClient()
  const [level, setLevel] = useState('')
  const [projectId, setProjectId] = useState('')

  const { data: projects = [] } = useQuery({
    queryKey: ['projects'],
    queryFn: api.listProjects,
  })

  const { data: logs = [], isLoading, refetch } = useQuery({
    queryKey: ['logs', level, projectId],
    queryFn: () =>
      api.listLogs({
        level: level || undefined,
        project_id: projectId || undefined,
        limit: 200,
      }),
    refetchInterval: 5000,
  })

  const clearMut = useMutation({
    mutationFn: () => api.clearLogs(projectId || undefined),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['logs'] }),
  })

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">Nhật ký xử lý (Logs)</h1>
          <p className="mt-1 text-sm text-slate-400">
            Theo dõi chi tiết từng giai đoạn pipeline; mọi thông tin nhạy cảm (API key) đều tự động được che trước khi lưu.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="secondary" size="sm" onClick={() => refetch()}>
            <RefreshCw className="h-3.5 w-3.5" />
            Làm mới
          </Button>
          <Button
            variant="danger"
            size="sm"
            onClick={() => {
              if (window.confirm('Xóa nhật ký đang lọc?')) clearMut.mutate()
            }}
          >
            <Trash2 className="h-3.5 w-3.5" />
            Xóa nhật ký
          </Button>
        </div>
      </div>

      <Card>
        <CardHeader className="flex flex-wrap items-center justify-between gap-3">
          <CardTitle>Bộ lọc nhật ký</CardTitle>
          <div className="flex flex-wrap gap-3">
            <Select className="w-52" value={projectId} onChange={(e) => setProjectId(e.target.value)}>
              <option value="">Tất cả dự án</option>
              {projects.map((p) => (
                <option key={p.id} value={p.id}>{p.name}</option>
              ))}
            </Select>
            <Select className="w-40" value={level} onChange={(e) => setLevel(e.target.value)}>
              <option value="">Tất cả mức độ</option>
              <option value="INFO">INFO</option>
              <option value="WARNING">WARNING</option>
              <option value="ERROR">ERROR</option>
            </Select>
          </div>
        </CardHeader>
        <CardContent className="p-0">
          <div className="max-h-[600px] divide-y divide-[#232734] overflow-y-auto font-mono text-xs">
            {isLoading && <div className="p-5 text-slate-400">Đang tải nhật ký...</div>}
            {!isLoading && logs.length === 0 && (
              <div className="p-8 text-center font-sans text-sm text-slate-500">Không có bản ghi nhật ký nào.</div>
            )}
            {logs.map((item) => (
              <div key={item.id} className="flex flex-col gap-1 px-4 py-3 hover:bg-[#161922]/60 sm:flex-row sm:items-start sm:gap-4">
                <span className="shrink-0 text-[11px] text-slate-500">{formatRelativeDate(item.created_at)}</span>
                <div className="flex shrink-0 items-center gap-2">
                  <Badge tone={item.level === 'ERROR' ? 'danger' : item.level === 'WARNING' ? 'warning' : 'accent'}>
                    {item.level}
                  </Badge>
                  <Badge tone="neutral">{item.stage}</Badge>
                </div>
                <span className="flex-1 whitespace-pre-wrap text-slate-200">{item.message}</span>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
