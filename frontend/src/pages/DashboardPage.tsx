import React from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Clock,
  Film,
  FolderKanban,
  PlusCircle,
} from 'lucide-react'
import { api, ProcessingLog, ProjectSummary } from '../lib/api'
import { formatDurationHuman, formatRelativeDate, jobStateLabelVi } from '../lib/utils'
import { Badge, Button, Card, CardContent, CardHeader, CardTitle, ProgressBar } from '../components/ui/primitives'

function statusBadge(status: string) {
  switch (status) {
    case 'completed':
    case 'COMPLETED':
      return <Badge tone="success">Hoàn thành</Badge>
    case 'processing':
      return <Badge tone="accent">Đang xử lý</Badge>
    case 'failed':
    case 'FAILED':
      return <Badge tone="danger">Thất bại</Badge>
    case 'cancelled':
    case 'CANCELLED':
      return <Badge tone="warning">Đã hủy</Badge>
    case 'ready':
      return <Badge tone="accent">Sẵn sàng</Badge>
    default:
      return <Badge tone="neutral">Bản nháp</Badge>
  }
}

export function DashboardPage() {
  const { data, isLoading, error } = useQuery({
    queryKey: ['dashboard'],
    queryFn: api.getDashboard,
    refetchInterval: 5000,
  })

  const stats = data?.stats || {
    total_projects: 0,
    completed_jobs: 0,
    processing_jobs: 0,
    failed_jobs: 0,
  }
  const recentProjects: ProjectSummary[] = data?.recent_projects || []
  const recentActivity: ProcessingLog[] = data?.recent_activity || []

  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">Tổng quan hệ thống</h1>
          <p className="mt-1 text-sm text-slate-400">
            Theo dõi tiến độ tạo phụ đề, dịch thuật tiếng Việt và trạng thái các tác vụ đang chạy cục bộ.
          </p>
        </div>
        <Link to="/new">
          <Button>
            <PlusCircle className="h-4 w-4" />
            Tạo dự án mới
          </Button>
        </Link>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
          Không thể kết nối Backend API: {(error as Error).message}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card>
          <CardContent className="flex items-center justify-between">
            <div>
              <div className="text-xs font-medium text-slate-400">Tổng số dự án</div>
              <div className="mt-1.5 text-2xl font-semibold text-white">{stats.total_projects}</div>
            </div>
            <div className="rounded-lg bg-[#315EFB]/15 p-2.5 text-[#7BA0FF]">
              <FolderKanban className="h-5 w-5" />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="flex items-center justify-between">
            <div>
              <div className="text-xs font-medium text-slate-400">Tác vụ hoàn thành</div>
              <div className="mt-1.5 text-2xl font-semibold text-emerald-400">{stats.completed_jobs}</div>
            </div>
            <div className="rounded-lg bg-emerald-500/15 p-2.5 text-emerald-400">
              <CheckCircle2 className="h-5 w-5" />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="flex items-center justify-between">
            <div>
              <div className="text-xs font-medium text-slate-400">Đang xử lý</div>
              <div className="mt-1.5 text-2xl font-semibold text-[#7BA0FF]">{stats.processing_jobs}</div>
            </div>
            <div className="rounded-lg bg-[#315EFB]/15 p-2.5 text-[#7BA0FF]">
              <Clock className="h-5 w-5" />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardContent className="flex items-center justify-between">
            <div>
              <div className="text-xs font-medium text-slate-400">Tác vụ thất bại</div>
              <div className="mt-1.5 text-2xl font-semibold text-rose-400">{stats.failed_jobs}</div>
            </div>
            <div className="rounded-lg bg-rose-500/15 p-2.5 text-rose-400">
              <AlertCircle className="h-5 w-5" />
            </div>
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader className="flex items-center justify-between">
            <CardTitle>Dự án gần đây</CardTitle>
            <Link to="/projects" className="text-xs font-medium text-[#7BA0FF] hover:underline">
              Xem tất cả
            </Link>
          </CardHeader>
          <CardContent className="divide-y divide-[#232734] p-0">
            {isLoading && <div className="p-5 text-sm text-slate-400">Đang tải dữ liệu...</div>}
            {!isLoading && recentProjects.length === 0 && (
              <div className="p-8 text-center">
                <Film className="mx-auto h-8 w-8 text-slate-600" />
                <p className="mt-2 text-sm text-slate-400">Chưa có dự án nào. Hãy tải video đầu tiên để bắt đầu.</p>
                <Link to="/new" className="mt-3 inline-block">
                  <Button size="sm">Tạo dự án ngay</Button>
                </Link>
              </div>
            )}
            {recentProjects.map((proj) => (
              <div key={proj.id} className="flex flex-col gap-2 px-5 py-4 hover:bg-[#161922]/60 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2.5">
                    <Link to={`/projects?id=${proj.id}`} className="truncate font-medium text-white hover:text-[#7BA0FF]">
                      {proj.name}
                    </Link>
                    {statusBadge(proj.status)}
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-3 text-xs text-slate-400">
                    <span>{proj.media ? `${proj.media.original_filename} (${formatDurationHuman(proj.media.duration_seconds)})` : 'Chưa nhập video'}</span>
                    <span>• {proj.segment_count} câu phụ đề</span>
                    <span>• Cập nhật {formatRelativeDate(proj.updated_at)}</span>
                  </div>
                  {proj.latest_job && ['PENDING', 'PROBING', 'EXTRACTING', 'TRANSCRIBING', 'TRANSLATING', 'VALIDATING'].includes(proj.latest_job.state) && (
                    <div className="mt-2 space-y-1">
                      <div className="flex justify-between text-[11px] text-slate-300">
                        <span>{jobStateLabelVi(proj.latest_job.state)}: {proj.latest_job.current_step_message}</span>
                        <span>{proj.latest_job.progress_percent.toFixed(0)}%</span>
                      </div>
                      <ProgressBar value={proj.latest_job.progress_percent} />
                    </div>
                  )}
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  <Link to={`/editor/${proj.id}`}>
                    <Button variant="secondary" size="sm">Mở trình sửa</Button>
                  </Link>
                </div>
              </div>
            ))}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-[#7BA0FF]" />
            <CardTitle>Hoạt động gần đây</CardTitle>
          </CardHeader>
          <CardContent className="max-h-[430px] space-y-3 overflow-y-auto">
            {recentActivity.length === 0 && (
              <p className="text-sm text-slate-500">Chưa có nhật ký hoạt động nào.</p>
            )}
            {recentActivity.map((log) => (
              <div key={log.id} className="rounded-lg border border-[#232734] bg-[#0E1016] p-3 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <Badge tone={log.level === 'ERROR' ? 'danger' : log.level === 'WARNING' ? 'warning' : 'accent'}>
                    {log.stage}
                  </Badge>
                  <span className="text-[11px] text-slate-500">{formatRelativeDate(log.created_at)}</span>
                </div>
                <p className="mt-1.5 leading-relaxed text-slate-300">{log.message}</p>
              </div>
            ))}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
