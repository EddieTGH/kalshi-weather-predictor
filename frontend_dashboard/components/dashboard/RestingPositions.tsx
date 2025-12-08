'use client';

import { useState, useEffect } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { positionsAPI, RestingOrder } from '@/lib/api';
import { Alert, AlertDescription } from '@/components/ui/alert';

export function RestingPositions() {
  const [orders, setOrders] = useState<RestingOrder[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const parseMarketDate = (ticker: string): Date | null => {
    try {
      // Extract date from ticker format like "KXHIGHDEN-25DEC06-B47.5"
      // The date part is "25DEC06" which means 2025-DEC-06
      const match = ticker.match(/(\d{2})([A-Z]{3})(\d{2})/);
      if (!match) return null;

      const [, year, monthStr, day] = match;
      const monthMap: { [key: string]: number } = {
        JAN: 0, FEB: 1, MAR: 2, APR: 3, MAY: 4, JUN: 5,
        JUL: 6, AUG: 7, SEP: 8, OCT: 9, NOV: 10, DEC: 11,
      };

      const month = monthMap[monthStr];
      if (month === undefined) return null;

      // Convert 2-digit year to 4-digit (assuming 20xx)
      const fullYear = 2000 + parseInt(year, 10);
      return new Date(fullYear, month, parseInt(day, 10));
    } catch {
      return null;
    }
  };

  const fetchOrders = async () => {
    try {
      setIsLoading(true);
      setError(null);
      const data = await positionsAPI.getRestingOrders();

      // Filter out markets from previous days
      const today = new Date();
      today.setHours(0, 0, 0, 0); // Start of today

      const filteredData = data.filter((order) => {
        const marketDate = parseMarketDate(order.ticker);
        // Keep the order if we can't parse the date (to be safe) or if the date is today or later
        return !marketDate || marketDate >= today;
      });

      setOrders(filteredData);
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to fetch resting orders';
      setError(errorMessage);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchOrders();

    // Refresh every 15 seconds
    const interval = setInterval(fetchOrders, 15000);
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

  if (isLoading) {
    return (
      <Card className="w-full">
        <CardHeader>
          <CardTitle>Resting Orders</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-center py-8 text-muted-foreground">
            Loading orders...
          </div>
        </CardContent>
      </Card>
    );
  }

  if (error) {
    return (
      <Card className="w-full">
        <CardHeader>
          <CardTitle>Resting Orders</CardTitle>
        </CardHeader>
        <CardContent>
          <Alert variant="destructive">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        </CardContent>
      </Card>
    );
  }

  if (orders.length === 0) {
    return (
      <Card className="w-full">
        <CardHeader>
          <CardTitle>Resting Orders</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-center py-8 text-muted-foreground">
            No resting orders
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card className="w-full">
      <CardHeader className="flex flex-row items-center justify-between">
        <CardTitle>Resting Orders</CardTitle>
        <button
          onClick={fetchOrders}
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
                <th className="text-center py-3 px-2 font-medium">Side</th>
                <th className="text-center py-3 px-2 font-medium">Action</th>
                <th className="text-right py-3 px-2 font-medium">Contracts</th>
                <th className="text-right py-3 px-2 font-medium">Order Price</th>
                <th className="text-right py-3 px-2 font-medium">Total Cost</th>
                <th className="text-right py-3 px-2 font-medium">Last Traded</th>
                <th className="text-right py-3 px-2 font-medium">Current Bid</th>
                <th className="text-right py-3 px-2 font-medium">Current Ask</th>
              </tr>
            </thead>
            <tbody>
              {orders.map((order, idx) => {
                const marketTitle = order.market_title || order.ticker || 'Unknown';
                const side = order.side || 'yes';
                const action = order.action || 'buy';
                const count = order.remaining_count || order.count || 0;
                const orderPrice = order.order_price ?? 0;
                const totalCost = order.total_cost ?? 0;
                const lastPrice = order.last_price ?? 0;
                const yesBid = order.yes_bid ?? 0;
                const yesAsk = order.yes_ask ?? 0;
                const noBid = order.no_bid ?? 0;
                const noAsk = order.no_ask ?? 0;

                const currentBid = side === 'yes' ? yesBid : noBid;
                const currentAsk = side === 'yes' ? yesAsk : noAsk;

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
                    <td className="text-center py-4 px-2">
                      <span
                        className={`px-2 py-1 rounded text-xs ${
                          side === 'yes'
                            ? 'bg-green-100 text-green-800'
                            : 'bg-red-100 text-red-800'
                        }`}
                      >
                        {side.toUpperCase()}
                      </span>
                    </td>
                    <td className="text-center py-4 px-2">
                      <span
                        className={`px-2 py-1 rounded text-xs ${
                          action === 'buy'
                            ? 'bg-blue-100 text-blue-800'
                            : 'bg-orange-100 text-orange-800'
                        }`}
                      >
                        {action.toUpperCase()}
                      </span>
                    </td>
                    <td className="text-right py-4 px-2">{count}</td>
                    <td className="text-right py-4 px-2 font-semibold">
                      {formatCentsShort(orderPrice)}
                    </td>
                    <td className="text-right py-4 px-2">{formatCents(totalCost)}</td>
                    <td className="text-right py-4 px-2 text-blue-600">
                      {formatCentsShort(lastPrice)}
                    </td>
                    <td className="text-right py-4 px-2 text-green-600">
                      {formatCentsShort(currentBid)}
                    </td>
                    <td className="text-right py-4 px-2 text-red-600">
                      {formatCentsShort(currentAsk)}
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
