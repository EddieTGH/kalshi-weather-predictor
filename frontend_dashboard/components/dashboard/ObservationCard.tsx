'use client';

import useSWR from 'swr';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { observationsAPI } from '@/lib/api';

export function ObservationCard() {
  const { data, error, isLoading } = useSWR(
    '/observations/latest',
    () => observationsAPI.getLatest(),
    { refreshInterval: 60000 } // Refresh every 60 seconds
  );

  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Current Temperature</CardTitle>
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
          <CardTitle>Current Temperature</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-destructive text-sm">Failed to load observation</div>
        </CardContent>
      </Card>
    );
  }

  const temp = data?.temperature_f;
  const timestamp = data?.iso_time;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Current Temperature</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="flex flex-col gap-2">
          <div className="text-5xl font-bold">
            {temp !== undefined ? `${temp.toFixed(1)}°F` : 'N/A'}
          </div>
          {timestamp && (
            <div className="text-sm text-muted-foreground">
              Updated: {new Date(timestamp).toLocaleString()}
            </div>
          )}
          <div className="text-xs text-muted-foreground">Station: KDEN (Denver)</div>
        </div>
      </CardContent>
    </Card>
  );
}
