'use client';

import useSWR from 'swr';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import { Badge } from '@/components/ui/badge';
import { signalsAPI } from '@/lib/api';

export function SignalsTable() {
  const { data, error, isLoading } = useSWR(
    '/signals/latest',
    () => signalsAPI.getLatest(),
    { refreshInterval: 60000 } // Refresh every 60 seconds
  );

  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Latest Betting Signals</CardTitle>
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
          <CardTitle>Latest Betting Signals</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-destructive text-sm">Failed to load signals</div>
        </CardContent>
      </Card>
    );
  }

  const signals = data || [];

  const getDecisionBadge = (decision: string) => {
    switch (decision) {
      case 'BUY':
        return <Badge variant="default">BUY</Badge>;
      case 'NO_EV':
        return <Badge variant="secondary">No EV</Badge>;
      case 'NO_MARGIN':
        return <Badge variant="secondary">No Margin</Badge>;
      case 'KELLY_ZERO':
        return <Badge variant="secondary">Kelly Zero</Badge>;
      default:
        return <Badge variant="outline">{decision}</Badge>;
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle>Latest Betting Signals ({signals.length})</CardTitle>
      </CardHeader>
      <CardContent>
        {signals.length === 0 ? (
          <div className="text-muted-foreground text-center py-8">
            No signals available
          </div>
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Ticker</TableHead>
                  <TableHead>Side</TableHead>
                  <TableHead>Model Prob</TableHead>
                  <TableHead>Market Prob</TableHead>
                  <TableHead>Edge</TableHead>
                  <TableHead>Kelly %</TableHead>
                  <TableHead>Count</TableHead>
                  <TableHead>Decision</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {signals.map((signal: any, index: number) => (
                  <TableRow key={index}>
                    <TableCell className="font-mono text-xs">
                      {signal.ticker}
                    </TableCell>
                    <TableCell>
                      <Badge variant={signal.side === 'yes' ? 'default' : 'secondary'}>
                        {signal.side?.toUpperCase()}
                      </Badge>
                    </TableCell>
                    <TableCell>{(signal.model_prob * 100).toFixed(1)}%</TableCell>
                    <TableCell>{(signal.market_prob * 100).toFixed(1)}%</TableCell>
                    <TableCell className={signal.edge > 0 ? 'text-green-600' : 'text-red-600'}>
                      {(signal.edge * 100).toFixed(1)}%
                    </TableCell>
                    <TableCell>{(signal.kelly_fraction * 100).toFixed(2)}%</TableCell>
                    <TableCell>{signal.count}</TableCell>
                    <TableCell>{getDecisionBadge(signal.decision)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
