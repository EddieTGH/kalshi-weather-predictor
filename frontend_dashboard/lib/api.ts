/**
 * API client for communicating with the dashboard backend.
 */
import { getToken, removeToken } from './auth';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

/**
 * API error class.
 */
export class APIError extends Error {
  constructor(
    message: string,
    public status: number,
    public data?: any
  ) {
    super(message);
    this.name = 'APIError';
  }
}

/**
 * Make an authenticated API request.
 */
async function apiRequest<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const token = getToken();

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...((options.headers as Record<string, string>) || {}),
  };

  // Add Authorization header if token exists
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }

  const response = await fetch(`${API_URL}${endpoint}`, {
    ...options,
    headers,
  });

  // Handle 401 Unauthorized - clear token and redirect to login
  if (response.status === 401) {
    removeToken();
    if (typeof window !== 'undefined') {
      window.location.href = '/login';
    }
    throw new APIError('Unauthorized', 401);
  }

  // Parse response
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new APIError(
      data.detail || data.message || 'API request failed',
      response.status,
      data
    );
  }

  return data;
}

/**
 * Authentication API.
 */
export const authAPI = {
  login: async (username: string, passwordHash: string) => {
    return apiRequest<{ access_token: string; token_type: string; username: string }>(
      '/auth/login',
      {
        method: 'POST',
        body: JSON.stringify({ username, password_hash: passwordHash }),
      }
    );
  },

  logout: async () => {
    return apiRequest('/auth/logout', { method: 'POST' });
  },

  verify: async () => {
    return apiRequest<{ valid: boolean; username: string; user_id: string }>('/auth/verify');
  },
};

/**
 * Predictions API.
 */
export const predictionsAPI = {
  getLatest: async () => {
    return apiRequest<any>('/api/predictions/latest');
  },

  getHistory: async (days: number = 7) => {
    return apiRequest<any[]>(`/api/predictions/history?days=${days}`);
  },
};

/**
 * Signals API.
 */
export const signalsAPI = {
  getLatest: async () => {
    return apiRequest<any[]>('/api/signals/latest');
  },

  getByDate: async (targetDate: string) => {
    return apiRequest<any[]>(`/api/signals?target_date=${targetDate}`);
  },
};

/**
 * Observations API.
 */
export const observationsAPI = {
  getLatest: async () => {
    return apiRequest<any>('/api/observations/latest');
  },

  getHistory: async (limit: number = 50, date?: string) => {
    const params = new URLSearchParams({ limit: limit.toString() });
    if (date) params.append('date', date);
    return apiRequest<any[]>(`/api/observations/history?${params}`);
  },
};

/**
 * Positions API.
 */
export interface Position {
  ticker: string;
  market_title: string;
  side: 'yes' | 'no';
  contracts: number;
  last_price: number;
  avg_price: number;
  cost: number;
  payout_if_right: number;
  market_value: number;
  unrealized_pnl: number;
  realized_pnl: number;
  total_pnl: number;
  total_return_pct: number;
  status: string;
}

export interface RestingOrder {
  ticker: string;
  market_title: string;
  side: 'yes' | 'no';
  action: 'buy' | 'sell';
  count: number;
  remaining_count: number;
  order_price: number;
  total_cost: number;
  last_price: number;
  yes_bid: number;
  yes_ask: number;
  no_bid: number;
  no_ask: number;
  status: string;
  order_id: string;
  created_time: string;
}

export const positionsAPI = {
  getActivePositions: async () => {
    const response = await apiRequest<{ positions: Position[] }>('/api/positions/active');
    return response.positions;
  },

  getRestingOrders: async () => {
    const response = await apiRequest<{ orders: RestingOrder[] }>('/api/positions/resting');
    return response.orders;
  },
};

/**
 * P&L API.
 */
export const pnlAPI = {
  getSummary: async () => {
    return apiRequest<any>('/api/pnl/summary');
  },

  getDaily: async (date: string) => {
    return apiRequest<any>(`/api/pnl/daily?date=${date}`);
  },
};

/**
 * Balance API.
 */
export const balanceAPI = {
  get: async () => {
    return apiRequest<any>('/api/balance');
  },
};

/**
 * Logs API.
 */
export const logsAPI = {
  get: async (lines: number = 100, keyword?: string, date?: string) => {
    const params = new URLSearchParams({ lines: lines.toString() });
    if (keyword) params.append('keyword', keyword);
    if (date) params.append('date', date);
    return apiRequest<{ lines: number; logs: string[] }>(`/api/logs?${params}`);
  },

  getInfo: async () => {
    return apiRequest<any>('/api/logs/info');
  },
};

/**
 * Bot Execution API.
 */
export interface BotExecutionRequest {
  simulation_mode?: boolean;
  max_exposure_cents?: number;
  max_position_count?: number;
  verbosity?: number;
  location?: string;
  prediction_hour?: number;
  prediction_window_end?: number;
  min_ev?: number;
  rel_margin?: number;
  kelly_frac?: number;
  f_cap?: number;
  enable_market_normalization?: boolean;
  max_bet_per_market_cents?: number;
  take_profit_cents?: number;
}

export interface BotExecutionBet {
  ticker: string;
  side: string;
  market_integers: number[];
  model_prob: number;
  market_prob: number;
  ev: number;
  kelly_fraction: number;
  count: number;
  price_cents: number;
  total_cost_cents: number;
  success: boolean;
  error?: string;
}

export interface BotExecutionResponse {
  success: boolean;
  message: string;
  simulation_mode: boolean;
  target_date: string;
  mu: number;
  sigma: number;
  range_95_low: number;
  range_95_high: number;
  markets_found: number;
  markets_evaluated: number;
  bets_attempted: number;
  bets_successful: number;
  bets_failed: number;
  total_capital_deployed_cents: number;
  bets: BotExecutionBet[];
  logs: string[];
  execution_time_seconds: number;
  timestamp: string;
  error?: string;
}

export const botAPI = {
  execute: async (params: BotExecutionRequest) => {
    return apiRequest<BotExecutionResponse>('/api/bot/execute', {
      method: 'POST',
      body: JSON.stringify(params),
    });
  },
};
