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
export const positionsAPI = {
  getActive: async () => {
    return apiRequest<{ positions: any[] }>('/api/positions/active');
  },

  getResting: async () => {
    return apiRequest<{ orders: any[] }>('/api/positions/resting');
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
