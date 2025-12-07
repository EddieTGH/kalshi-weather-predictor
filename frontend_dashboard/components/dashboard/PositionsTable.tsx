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
import { positionsAPI } from '@/lib/api';

export function PositionsTable() {
  const { data, error, isLoading } = useSWR(
    '/positions/active',
    () => positionsAPI.getActive(),
    { refreshInterval: 15000 } // Refresh every 15 seconds
  );

  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Active Positions</CardTitle>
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
          <CardTitle>Active Positions</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-destructive text-sm">Failed to load positions</div>
        </CardContent>
      </Card>
    );
  }

  const positions = data?.positions || [];

  return (
    <Card>
      <CardHeader>
        <CardTitle>Active Positions ({positions.length})</CardTitle>
      </CardHeader>
      <CardContent>
        {positions.length === 0 ? (
          <div className="text-muted-foreground text-center py-8">
            No active positions
          </div>
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Ticker</TableHead>
                <TableHead>Side</TableHead>
                <TableHead>Count</TableHead>
                <TableHead>Avg Price</TableHead>
                <TableHead>Exposure</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {positions.map((position: any, index: number) => {
                const exposure = (position.market_exposure || 0) / 100;
                return (
                  <TableRow key={index}>
                    <TableCell className="font-mono text-sm">
                      {position.ticker}
                    </TableCell>
                    <TableCell>
                      <Badge variant={position.side === 'yes' ? 'default' : 'secondary'}>
                        {position.side?.toUpperCase()}
                      </Badge>
                    </TableCell>
                    <TableCell>{position.position}</TableCell>
                    <TableCell>${(position.average_price / 100).toFixed(2)}</TableCell>
                    <TableCell>${exposure.toFixed(2)}</TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}
