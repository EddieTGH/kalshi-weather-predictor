/**
 * Authentication hook for managing user login state.
 */
'use client';

import { useState, useEffect } from 'react';
import { useRouter } from 'next/navigation';
import { hashPassword, setToken, removeToken, getUsername, isAuthenticated } from '@/lib/auth';
import { authAPI } from '@/lib/api';

export function useAuth() {
  const router = useRouter();
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [username, setUsername] = useState<string | null>(null);

  // Check authentication status on mount
  useEffect(() => {
    if (isAuthenticated()) {
      const user = getUsername();
      setUsername(user);
    }
  }, []);

  /**
   * Login with username and password.
   */
  const login = async (username: string, password: string) => {
    setIsLoading(true);
    setError(null);

    try {
      // Hash password with bcrypt
      const passwordHash = await hashPassword(password);

      // Call login API
      const response = await authAPI.login(username, passwordHash);

      // Store token
      setToken(response.access_token);
      setUsername(response.username);

      // Redirect to dashboard
      router.push('/');

      return true;
    } catch (err: any) {
      const errorMessage = err.message || 'Login failed';
      setError(errorMessage);
      return false;
    } finally {
      setIsLoading(false);
    }
  };

  /**
   * Logout and clear token.
   */
  const logout = async () => {
    try {
      await authAPI.logout();
    } catch (error) {
      // Ignore logout errors
    } finally {
      removeToken();
      setUsername(null);
      router.push('/login');
    }
  };

  /**
   * Verify token validity.
   */
  const verifyToken = async () => {
    try {
      const response = await authAPI.verify();
      return response.valid;
    } catch (error) {
      return false;
    }
  };

  return {
    isAuthenticated: isAuthenticated(),
    username,
    isLoading,
    error,
    login,
    logout,
    verifyToken,
  };
}
