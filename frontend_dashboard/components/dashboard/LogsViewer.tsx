'use client';

import { useState } from 'react';
import useSWR from 'swr';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Button } from '@/components/ui/button';
import { logsAPI } from '@/lib/api';

export function LogsViewer() {
  const [lines, setLines] = useState(100);
  const [keyword, setKeyword] = useState('');
  const [searchKeyword, setSearchKeyword] = useState('');

  const { data, error, isLoading, mutate } = useSWR(
    ['/logs', lines, searchKeyword],
    () => logsAPI.get(lines, searchKeyword || undefined),
    { refreshInterval: 15000 } // Refresh every 15 seconds
  );

  const handleSearch = () => {
    setSearchKeyword(keyword);
  };

  const handleClear = () => {
    setKeyword('');
    setSearchKeyword('');
  };

  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>Bot Logs</CardTitle>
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
          <CardTitle>Bot Logs</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-destructive text-sm">Failed to load logs</div>
        </CardContent>
      </Card>
    );
  }

  const logs = data?.logs || [];

  return (
    <Card>
      <CardHeader>
        <CardTitle>Bot Logs ({logs.length} lines)</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="space-y-4">
          {/* Search Controls */}
          <div className="flex items-end gap-4">
            <div className="flex-1">
              <Label htmlFor="keyword">Search Keyword</Label>
              <Input
                id="keyword"
                value={keyword}
                onChange={(e) => setKeyword(e.target.value)}
                placeholder="Filter logs by keyword..."
                onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
              />
            </div>
            <div className="w-32">
              <Label htmlFor="lines">Lines</Label>
              <Input
                id="lines"
                type="number"
                value={lines}
                onChange={(e) => setLines(Number(e.target.value))}
                min={10}
                max={1000}
              />
            </div>
            <Button onClick={handleSearch}>Search</Button>
            <Button variant="outline" onClick={handleClear}>Clear</Button>
            <Button variant="outline" onClick={() => mutate()}>Refresh</Button>
          </div>

          {/* Logs Display */}
          <div className="bg-black rounded-lg p-4 overflow-x-auto">
            <pre className="text-xs text-green-400 font-mono whitespace-pre-wrap">
              {logs.length === 0 ? (
                <span className="text-gray-500">No logs found</span>
              ) : (
                logs.join('')
              )}
            </pre>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
