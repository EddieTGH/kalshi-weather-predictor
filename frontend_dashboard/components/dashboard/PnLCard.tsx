'use client';

import useSWR from 'swr';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { pnlAPI } from '@/lib/api';

export function PnLCard() {
  const { data, error, isLoading } = useSWR(
    '/pnl/summary',
    () => pnlAPI.getSummary(),
    { refreshInterval: 15000 } // Refresh every 15 seconds
  );

  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>P&L Summary</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-muted-foreground">Loading...</div>
        </CardContent>
      </Card>
    );
  }

  if (error) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>P&L Summary</CardTitle>
        </CardContent>
        <CardContent>
          <div className="text-destructive text-sm">Failed to load P&L data</div>
        </CardContent>
      </Card>
    );
  }

  if (!data) {
    return null;
  }

  const totalPnL = (data.total_pnl_cents || 0) / 100;
  const isProfitable = totalPnL >= 0;

  return (
    <Card>
      <CardHeader>
        <CardTitle>P&L Summary</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="space-y-4">
          <div>
            <div className="text-sm text-muted-foreground mb-1">Total P&L</div>
            <div className={`text-4xl font-bold ${isProfitable ? 'text-green-600' : 'text-red-600'}`}>
              {isProfitable ? '+' : ''} ${totalPnL.toFixed(2)}
            </div>
          </div>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <div className="text-xs text-muted-foreground mb-1">Win Rate</div>
              <div className="text-xl font-semibold">{data.win_rate.toFixed(1)}%</div>
            </div>
            <div>
              <div className="text-xs text-muted-foreground mb-1">Total Trades</div>
              <div className="text-xl font-semibold">{data.total_trades}</div>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-4 text-sm">
            <div>
              <div className="text-xs text-muted-foreground">Winners</div>
              <div className="font-medium text-green-600">{data.winning_trades}</div>
            </div>
            <div>
              <div className="text-xs text-muted-foreground">Losers</div>
              <div className="font-medium text-red-600">{data.losing_trades}</div>
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
