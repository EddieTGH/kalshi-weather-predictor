'use client';

import useSWR from 'swr';
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/card';
import { predictionsAPI } from '@/lib/api';

export function PredictionCard() {
  const { data, error, isLoading } = useSWR(
    '/predictions/latest',
    () => predictionsAPI.getLatest(),
    {
      refreshInterval: 60000, // Refresh every 60 seconds
      revalidateOnFocus: false, // Don't refetch on window focus
      revalidateOnReconnect: false, // Don't refetch on reconnect
      dedupingInterval: 10000, // Prevent duplicate requests within 10 seconds
    }
  );

  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Latest Prediction</CardTitle>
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
          <CardTitle>Latest Prediction</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-destructive text-sm">Failed to load prediction</div>
        </CardContent>
      </Card>
    );
  }

  if (!data) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Latest Prediction</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-muted-foreground">No predictions available</div>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Latest Prediction</CardTitle>
        <CardDescription>Target: {data.target_date}</CardDescription>
      </CardHeader>
      <CardContent>
        <div className="space-y-4">
          <div>
            <div className="text-sm text-muted-foreground mb-1">Mean Temperature (μ)</div>
            <div className="text-3xl font-bold">{data.mu.toFixed(1)}°F</div>
          </div>
          <div>
            <div className="text-sm text-muted-foreground mb-1">Std Deviation (σ)</div>
            <div className="text-2xl font-semibold">{data.sigma.toFixed(1)}°F</div>
          </div>
          <div className="text-xs text-muted-foreground">
            Run at: {new Date(data.iso_time).toLocaleString()}
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
