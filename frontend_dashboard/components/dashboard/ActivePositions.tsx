'use client';

import { useState, useEffect } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { positionsAPI, Position } from '@/lib/api';
import { Alert, AlertDescription } from '@/components/ui/alert';

export function ActivePositions() {
  const [positions, setPositions] = useState<Position[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchPositions = async () => {
    try {
      setIsLoading(true);
      setError(null);
      const data = await positionsAPI.getActivePositions();
      setPositions(data);
    } catch (err: any) {
      setError(err.message || 'Failed to fetch positions');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchPositions();

    // Refresh every 15 seconds
    const interval = setInterval(fetchPositions, 15000);
    return () => clearInterval(interval);
  }, []);

  const formatCents = (cents: number | undefined | null) => {
    const value = cents ?? 0;
    if (isNaN(value) || !isFinite(value)) return '$0.00';
    return `$${(value / 100).toFixed(2)}`;
  };

  const formatCentsShort = (cents: number | undefined | null) => {
    const value = cents ?? 0;
    if (isNaN(value) || !isFinite(value)) return '0¢';
    return `${Math.round(value)}¢`;
  };

  const formatReturn = (pnl: number, percentage: number) => {
    const sign = pnl >= 0 ? '+' : '';
    const color = pnl >= 0 ? 'text-green-600' : 'text-red-600';
    const pct = isNaN(percentage) || !isFinite(percentage) ? 0 : percentage;
    return (
      <span className={color}>
        {sign}{formatCents(pnl)} ({sign}{pct.toFixed(0)}%)
      </span>
    );
  };

  if (isLoading) {
    return (
      <Card className="w-full">
        <CardHeader>
          <CardTitle>Active Positions</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-center py-8 text-muted-foreground">
            Loading positions...
          </div>
        </CardContent>
      </Card>
    );
  }

  if (error) {
    return (
      <Card className="w-full">
        <CardHeader>
          <CardTitle>Active Positions</CardTitle>
        </CardHeader>
        <CardContent>
          <Alert variant="destructive">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        </CardContent>
      </Card>
    );
  }

  if (positions.length === 0) {
    return (
      <Card className="w-full">
        <CardHeader>
          <CardTitle>Active Positions</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-center py-8 text-muted-foreground">
            No active positions
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card className="w-full">
      <CardHeader className="flex flex-row items-center justify-between">
        <CardTitle>Active Positions</CardTitle>
        <button
          onClick={fetchPositions}
          className="text-sm text-muted-foreground hover:text-foreground"
        >
          Refresh
        </button>
      </CardHeader>
      <CardContent>
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b text-sm text-muted-foreground">
                <th className="text-left py-3 px-2 font-medium">Market</th>
                <th className="text-right py-3 px-2 font-medium">Last traded</th>
                <th className="text-right py-3 px-2 font-medium">Contracts</th>
                <th className="text-right py-3 px-2 font-medium">Avg price</th>
                <th className="text-right py-3 px-2 font-medium">Cost</th>
                <th className="text-right py-3 px-2 font-medium">Payout if right</th>
                <th className="text-right py-3 px-2 font-medium">Market value</th>
                <th className="text-right py-3 px-2 font-medium">Total return</th>
              </tr>
            </thead>
            <tbody>
              {positions.map((position, idx) => {
                const marketTitle = position.market_title || position.ticker || 'Unknown';
                const lastPrice = position.last_price ?? 0;
                const contracts = position.contracts ?? 0;
                const avgPrice = position.avg_price ?? 0;
                const cost = position.cost ?? 0;
                const payoutIfRight = position.payout_if_right ?? 0;
                const marketValue = position.market_value ?? 0;
                const totalPnl = position.total_pnl ?? 0;
                const totalReturnPct = position.total_return_pct ?? 0;

                return (
                  <tr key={idx} className="border-b hover:bg-secondary/10">
                    <td className="py-4 px-2">
                      <div className="flex items-center gap-2">
                        <div className="w-10 h-10 bg-secondary rounded flex-shrink-0" />
                        <div>
                          <div className="font-medium">{marketTitle}</div>
                        </div>
                      </div>
                    </td>
                    <td className="text-right py-4 px-2 text-blue-600">
                      {formatCentsShort(lastPrice)}
                    </td>
                    <td className="text-right py-4 px-2">{contracts}</td>
                    <td className="text-right py-4 px-2">{formatCentsShort(avgPrice)}</td>
                    <td className="text-right py-4 px-2">{formatCents(cost)}</td>
                    <td className="text-right py-4 px-2">
                      {formatCents(payoutIfRight)} (+{formatCents(payoutIfRight - cost)})
                    </td>
                    <td className="text-right py-4 px-2">{formatCents(marketValue)}</td>
                    <td className="text-right py-4 px-2">
                      {formatReturn(totalPnl, totalReturnPct)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}
