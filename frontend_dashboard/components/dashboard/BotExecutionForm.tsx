'use client';

import { useState, useEffect, useRef, useCallback } from 'react';
import { mutate } from 'swr';
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import { botAPI, BotExecutionRequest, BotExecutionResponse } from '@/lib/api';
import { Alert, AlertDescription } from '@/components/ui/alert';

export function BotExecutionForm() {
  const [isExecuting, setIsExecuting] = useState(false);
  const [result, setResult] = useState<BotExecutionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [isAutoMode, setIsAutoMode] = useState(false);
  const [predictionTime, setPredictionTime] = useState<string>('11:27');
  const [timeUntilExecution, setTimeUntilExecution] = useState<string>('');
  const [autoExecutionStatus, setAutoExecutionStatus] = useState<string>('');
  const intervalRef = useRef<NodeJS.Timeout | null>(null);
  const hasExecutedRef = useRef<boolean>(false);

  // Form state
  const [params, setParams] = useState<BotExecutionRequest>({
    simulation_mode: true,
    max_exposure_cents: 3000,
    max_position_count: 10,
    prediction_hour: 11,
    prediction_window_end: 16,
    max_bet_per_market_cents: 200,
    take_profit_cents: 15,
    // Advanced parameters
    verbosity: 1,
    location: 'DEN',
    min_ev: 0.01,
    rel_margin: 0.02,
    kelly_frac: 0.5,
    f_cap: 0.02,
    enable_market_normalization: false,
  });

  const handleExecute = useCallback(async () => {
    setIsExecuting(true);
    setError(null);
    setResult(null);

    try {
      const response = await botAPI.execute(params);
      setResult(response);

      // Update the Latest Prediction component with the new prediction data
      if (response.success) {
        const predictionData = {
          target_date: response.target_date,
          mu: response.mu,
          sigma: response.sigma,
          iso_time: response.timestamp,
          range_95_low: response.range_95_low,
          range_95_high: response.range_95_high,
        };

        // Update SWR cache to refresh PredictionCard immediately
        // Use async function pattern and revalidate: false to prevent fetching stale data
        await mutate(
          '/predictions/latest',
          async () => predictionData,
          { revalidate: false, populateCache: true }
        );
      }
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to execute bot';
      setError(errorMessage);
    } finally {
      setIsExecuting(false);
    }
  }, [params]);

  const handleAutoExecute = useCallback(async () => {
    setAutoExecutionStatus('🤖 Auto-executing bot at scheduled time...');
    await handleExecute();
    setAutoExecutionStatus('✅ Auto-execution complete');

    // Reset for next execution tomorrow
    setTimeout(() => {
      hasExecutedRef.current = false;
      setAutoExecutionStatus('');
    }, 5000);
  }, [handleExecute]);

  const handleSaveAutoMode = useCallback(() => {
    setAutoExecutionStatus('✅ Auto-mode settings saved. Bot will execute at ' + predictionTime);
    setTimeout(() => {
      if (!hasExecutedRef.current) {
        setAutoExecutionStatus('');
      }
    }, 3000);
  }, [predictionTime]);

  // Countdown timer and auto-execution
  useEffect(() => {
    if (!isAutoMode) {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
      setTimeUntilExecution('');
      setAutoExecutionStatus('');
      hasExecutedRef.current = false;
      return;
    }

    const updateCountdown = () => {
      const now = new Date();
      const [hours, minutes] = predictionTime.split(':').map(Number);

      const targetTime = new Date(now);
      targetTime.setHours(hours, minutes, 0, 0);

      // If target time has passed today, set it for tomorrow
      if (targetTime <= now) {
        targetTime.setDate(targetTime.getDate() + 1);
      }

      const diffMs = targetTime.getTime() - now.getTime();

      // Check if we should execute (within 1 second of target time)
      if (diffMs <= 1000 && diffMs >= -1000 && !hasExecutedRef.current && !isExecuting) {
        hasExecutedRef.current = true;
        handleAutoExecute();
        return;
      }

      // Format the countdown
      const totalSeconds = Math.floor(diffMs / 1000);
      const hours24 = Math.floor(totalSeconds / 3600);
      const mins = Math.floor((totalSeconds % 3600) / 60);
      const secs = totalSeconds % 60;

      setTimeUntilExecution(
        `${hours24}h ${mins.toString().padStart(2, '0')}m ${secs.toString().padStart(2, '0')}s`
      );
    };

    // Initial update
    updateCountdown();

    // Set up interval (update every second)
    intervalRef.current = setInterval(updateCountdown, 1000);

    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
      }
    };
  }, [isAutoMode, predictionTime, isExecuting, handleAutoExecute]);

  const updateParam = (key: keyof BotExecutionRequest, value: unknown) => {
    setParams((prev) => ({ ...prev, [key]: value }));
  };

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle>Execute Trading Bot</CardTitle>
        <CardDescription>Run the bot with custom parameters</CardDescription>
      </CardHeader>
      <CardContent>
        <div className="space-y-6">
          {/* Manual/Auto Mode Toggle */}
          <div className={`p-4 border-2 rounded-lg ${
            isAutoMode
              ? 'border-purple-500 bg-purple-50/50'
              : 'border-gray-500 bg-gray-50/50'
          }`}>
            <div className="flex items-center justify-between">
              <div className="flex-1">
                <div className="flex items-center gap-2">
                  <Label htmlFor="auto_mode" className="text-base font-semibold">
                    {isAutoMode ? '⏰ Auto Mode' : '👤 Manual Mode'}
                  </Label>
                </div>
                <p className="text-sm mt-1 text-muted-foreground">
                  {isAutoMode
                    ? 'Bot will automatically execute at the scheduled prediction time'
                    : 'Manually execute bot with the Execute Bot button'}
                </p>
              </div>
              <Switch
                id="auto_mode"
                checked={isAutoMode}
                onCheckedChange={(checked) => setIsAutoMode(checked)}
                disabled={isExecuting}
              />
            </div>
          </div>

          {/* Auto Mode Settings */}
          {isAutoMode && (
            <div className="p-4 border rounded-lg bg-purple-50/30 space-y-4">
              <div className="space-y-2">
                <Label htmlFor="prediction_time">Prediction Time (Local Timezone)</Label>
                <Input
                  id="prediction_time"
                  type="time"
                  value={predictionTime}
                  onChange={(e) => setPredictionTime(e.target.value)}
                  disabled={isExecuting}
                  className="max-w-xs"
                />
                <p className="text-xs text-muted-foreground">
                  Bot will automatically execute at this time daily
                </p>
              </div>

              {/* Countdown Timer */}
              {timeUntilExecution && (
                <div className="p-3 bg-white border border-purple-200 rounded-lg">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-medium text-muted-foreground">
                      Time until execution:
                    </span>
                    <span className="text-lg font-bold text-purple-700">
                      {timeUntilExecution}
                    </span>
                  </div>
                </div>
              )}

              {/* Auto Execution Status */}
              {autoExecutionStatus && (
                <Alert className="bg-purple-50 border-purple-200">
                  <AlertDescription className="font-medium">
                    {autoExecutionStatus}
                  </AlertDescription>
                </Alert>
              )}
            </div>
          )}

          {/* Simulation Mode Toggle */}
          <div className={`p-4 border-2 rounded-lg ${
            params.simulation_mode
              ? 'border-blue-500 bg-blue-50/50'
              : 'border-red-500 bg-red-50/50'
          }`}>
            <div className="flex items-center justify-between">
              <div className="flex-1">
                <div className="flex items-center gap-2">
                  <Label htmlFor="simulation_mode" className="text-base font-semibold">
                    {params.simulation_mode ? '🔵 Simulation Mode' : '🔴 Live Trading Mode'}
                  </Label>
                </div>
                <p className="text-sm mt-1 text-muted-foreground">
                  {params.simulation_mode
                    ? 'Safe mode - Orders will be evaluated but NOT placed on Kalshi. No money will be spent.'
                    : '⚠️ LIVE MODE - Real orders will be placed and money will be spent!'}
                </p>
              </div>
              <Switch
                id="simulation_mode"
                checked={params.simulation_mode}
                onCheckedChange={(checked) => updateParam('simulation_mode', checked)}
                disabled={isExecuting}
              />
            </div>
          </div>

          {/* Basic Parameters */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-2">
              <Label htmlFor="max_exposure_cents">Max Exposure (cents)</Label>
              <Input
                id="max_exposure_cents"
                type="number"
                value={params.max_exposure_cents}
                onChange={(e) => updateParam('max_exposure_cents', parseInt(e.target.value))}
                min={100}
                max={100000}
                disabled={isExecuting}
              />
              <p className="text-xs text-muted-foreground">
                ${((params.max_exposure_cents || 0) / 100).toFixed(2)} total capital
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="max_position_count">Max Position Count</Label>
              <Input
                id="max_position_count"
                type="number"
                value={params.max_position_count}
                onChange={(e) => updateParam('max_position_count', parseInt(e.target.value))}
                min={1}
                max={50}
                disabled={isExecuting}
              />
            </div>

            <div className="space-y-2">
              <Label htmlFor="max_bet_per_market_cents">Max Bet Per Market (cents)</Label>
              <Input
                id="max_bet_per_market_cents"
                type="number"
                value={params.max_bet_per_market_cents}
                onChange={(e) => updateParam('max_bet_per_market_cents', parseInt(e.target.value))}
                min={10}
                max={10000}
                disabled={isExecuting}
              />
              <p className="text-xs text-muted-foreground">
                ${((params.max_bet_per_market_cents || 0) / 100).toFixed(2)} per market
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="take_profit_cents">Take Profit (cents)</Label>
              <Input
                id="take_profit_cents"
                type="number"
                value={params.take_profit_cents}
                onChange={(e) => updateParam('take_profit_cents', parseInt(e.target.value))}
                min={1}
                max={100}
                disabled={isExecuting}
              />
              <p className="text-xs text-muted-foreground">
                Auto-sell at entry + {params.take_profit_cents}¢
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="prediction_hour">Prediction Hour</Label>
              <Input
                id="prediction_hour"
                type="number"
                value={params.prediction_hour}
                onChange={(e) => updateParam('prediction_hour', parseInt(e.target.value))}
                min={0}
                max={23}
                disabled={isExecuting}
              />
              <p className="text-xs text-muted-foreground">Hour of day (0-23)</p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="prediction_window_end">Window End Hour</Label>
              <Input
                id="prediction_window_end"
                type="number"
                value={params.prediction_window_end}
                onChange={(e) => updateParam('prediction_window_end', parseInt(e.target.value))}
                min={0}
                max={23}
                disabled={isExecuting}
              />
              <p className="text-xs text-muted-foreground">Latest hour to allow predictions</p>
            </div>
          </div>

          {/* Advanced Parameters Toggle */}
          <Button
            variant="outline"
            size="sm"
            onClick={() => setShowAdvanced(!showAdvanced)}
            disabled={isExecuting}
          >
            {showAdvanced ? 'Hide' : 'Show'} Advanced Parameters
          </Button>

          {/* Advanced Parameters */}
          {showAdvanced && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 p-4 border rounded-lg">
              <div className="space-y-2">
                <Label htmlFor="min_ev">Min Expected Value</Label>
                <Input
                  id="min_ev"
                  type="number"
                  step="0.001"
                  value={params.min_ev}
                  onChange={(e) => updateParam('min_ev', parseFloat(e.target.value))}
                  disabled={isExecuting}
                />
                <p className="text-xs text-muted-foreground">Minimum EV to place trade</p>
              </div>

              <div className="space-y-2">
                <Label htmlFor="rel_margin">Relative Margin</Label>
                <Input
                  id="rel_margin"
                  type="number"
                  step="0.01"
                  value={params.rel_margin}
                  onChange={(e) => updateParam('rel_margin', parseFloat(e.target.value))}
                  disabled={isExecuting}
                />
                <p className="text-xs text-muted-foreground">Model must exceed market by this</p>
              </div>

              <div className="space-y-2">
                <Label htmlFor="kelly_frac">Kelly Fraction</Label>
                <Input
                  id="kelly_frac"
                  type="number"
                  step="0.1"
                  value={params.kelly_frac}
                  onChange={(e) => updateParam('kelly_frac', parseFloat(e.target.value))}
                  disabled={isExecuting}
                />
                <p className="text-xs text-muted-foreground">Fraction of full Kelly</p>
              </div>

              <div className="space-y-2">
                <Label htmlFor="f_cap">Kelly Cap</Label>
                <Input
                  id="f_cap"
                  type="number"
                  step="0.01"
                  min="0.01"
                  max="1.0"
                  value={params.f_cap}
                  onChange={(e) => updateParam('f_cap', parseFloat(e.target.value))}
                  disabled={isExecuting}
                />
                <p className="text-xs text-muted-foreground">Max fraction per trade (0.01-1.0)</p>
              </div>

              <div className="space-y-2">
                <Label htmlFor="location">Location</Label>
                <Input
                  id="location"
                  type="text"
                  value={params.location}
                  onChange={(e) => updateParam('location', e.target.value)}
                  disabled={isExecuting}
                />
              </div>

              <div className="space-y-2">
                <Label htmlFor="verbosity">Verbosity</Label>
                <Input
                  id="verbosity"
                  type="number"
                  value={params.verbosity}
                  onChange={(e) => updateParam('verbosity', parseInt(e.target.value))}
                  min={0}
                  max={2}
                  disabled={isExecuting}
                />
              </div>
            </div>
          )}

          {/* Execute/Save Button */}
          {isAutoMode ? (
            <Button
              onClick={handleSaveAutoMode}
              disabled={isExecuting}
              className="w-full bg-purple-600 hover:bg-purple-700"
              size="lg"
            >
              💾 Save Auto-Mode Settings
            </Button>
          ) : (
            <Button
              onClick={handleExecute}
              disabled={isExecuting}
              className="w-full"
              size="lg"
            >
              {isExecuting ? '⏳ Executing Bot...' : '🚀 Execute Bot'}
            </Button>
          )}

          {/* Error Display */}
          {error && (
            <Alert variant="destructive">
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}

          {/* Results Display */}
          {result && (
            <div className="space-y-4 p-4 border rounded-lg bg-secondary/10">
              <div className="flex items-center justify-between">
                <h3 className="text-lg font-semibold">
                  {result.success ? '✓ Execution Complete' : '✗ Execution Failed'}
                </h3>
                <div className={`px-3 py-1 rounded-full text-sm font-semibold ${
                  result.simulation_mode
                    ? 'bg-blue-100 text-blue-800'
                    : 'bg-red-100 text-red-800'
                }`}>
                  {result.simulation_mode ? '🔵 SIMULATION' : '🔴 LIVE TRADING'}
                </div>
              </div>

              {/* Prediction Details */}
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <div className="text-sm text-muted-foreground">Target Date</div>
                  <div className="font-semibold">{result.target_date}</div>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground">Prediction</div>
                  <div className="font-semibold">
                    {result.mu.toFixed(1)}°F ± {result.sigma.toFixed(1)}°F
                  </div>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground">95% Range</div>
                  <div className="font-semibold">
                    {result.range_95_low.toFixed(1)}°F - {result.range_95_high.toFixed(1)}°F
                  </div>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground">Execution Time</div>
                  <div className="font-semibold">{result.execution_time_seconds.toFixed(1)}s</div>
                </div>
              </div>

              {/* Market Stats */}
              <div className="grid grid-cols-3 gap-4">
                <div>
                  <div className="text-sm text-muted-foreground">Markets Found</div>
                  <div className="text-2xl font-bold">{result.markets_found}</div>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground">Bets Successful</div>
                  <div className="text-2xl font-bold text-green-600">{result.bets_successful}</div>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground">Capital Deployed</div>
                  <div className="text-2xl font-bold">
                    ${(result.total_capital_deployed_cents / 100).toFixed(2)}
                  </div>
                </div>
              </div>

              {/* Bets Table */}
              {result.bets.length > 0 && (
                <div className="overflow-x-auto">
                  <h4 className="font-semibold mb-2">Bets Placed ({result.bets.length})</h4>
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b">
                        <th className="text-left p-2">Market</th>
                        <th className="text-left p-2">Side</th>
                        <th className="text-right p-2">Count</th>
                        <th className="text-right p-2">Price</th>
                        <th className="text-right p-2">Cost</th>
                        <th className="text-right p-2">EV</th>
                        <th className="text-center p-2">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.bets.map((bet, idx) => (
                        <tr key={idx} className="border-b">
                          <td className="p-2 font-mono text-xs">{bet.ticker}</td>
                          <td className="p-2">
                            <span
                              className={`px-2 py-1 rounded text-xs ${
                                bet.side === 'yes'
                                  ? 'bg-green-100 text-green-800'
                                  : 'bg-red-100 text-red-800'
                              }`}
                            >
                              {bet.side.toUpperCase()}
                            </span>
                          </td>
                          <td className="p-2 text-right">{bet.count}</td>
                          <td className="p-2 text-right">{bet.price_cents}¢</td>
                          <td className="p-2 text-right">
                            ${(bet.total_cost_cents / 100).toFixed(2)}
                          </td>
                          <td className="p-2 text-right">{(bet.ev * 100).toFixed(1)}¢</td>
                          <td className="p-2 text-center">
                            {bet.success ? (
                              <span className="text-green-600">✓</span>
                            ) : (
                              <span className="text-red-600" title={bet.error}>
                                ✗
                              </span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {result.error && (
                <Alert variant="destructive">
                  <AlertDescription>{result.error}</AlertDescription>
                </Alert>
              )}

              {/* Execution Logs */}
              {result.logs && result.logs.length > 0 && (
                <div className="mt-4">
                  <details className="group">
                    <summary className="cursor-pointer font-semibold mb-2 hover:underline">
                      📋 Execution Logs ({result.logs.length} lines)
                    </summary>
                    <div className="mt-2 p-4 bg-black text-green-400 rounded-lg overflow-x-auto max-h-96 overflow-y-auto font-mono text-xs">
                      {result.logs.map((log, idx) => (
                        <div key={idx} className="whitespace-pre-wrap">
                          {log}
                        </div>
                      ))}
                    </div>
                  </details>
                </div>
              )}
            </div>
          )}
        </div>
      </CardContent>
    </Card>
  );
}
