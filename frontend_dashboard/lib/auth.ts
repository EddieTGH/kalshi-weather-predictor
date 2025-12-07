/**
 * Authentication utilities for JWT token management and password hashing.
 */
import * as bcrypt from 'bcryptjs';
import { jwtVerify } from 'jose';

const TOKEN_KEY = 'auth_token';

/**
 * Hash a password with bcrypt before sending to server.
 * Uses 10 rounds of hashing for performance.
 */
export async function hashPassword(password: string): Promise<string> {
  const salt = await bcrypt.genSalt(10);
  const hash = await bcrypt.hash(password, salt);
  return hash;
}

/**
 * Store JWT token in localStorage.
 */
export function setToken(token: string): void {
  if (typeof window !== 'undefined') {
    localStorage.setItem(TOKEN_KEY, token);
  }
}

/**
 * Get JWT token from localStorage.
 */
export function getToken(): string | null {
  if (typeof window !== 'undefined') {
    return localStorage.getItem(TOKEN_KEY);
  }
  return null;
}

/**
 * Remove JWT token from localStorage.
 */
export function removeToken(): void {
  if (typeof window !== 'undefined') {
    localStorage.removeItem(TOKEN_KEY);
  }
}

/**
 * Check if user is authenticated (has valid token).
 */
export function isAuthenticated(): boolean {
  return getToken() !== null;
}

/**
 * Decode JWT token to extract user information.
 * Note: This doesn't verify the signature - use for display purposes only.
 */
export async function decodeToken(token: string): Promise<any> {
  try {
    const secret = new TextEncoder().encode(process.env.JWT_SECRET || 'secret');
    const { payload } = await jwtVerify(token, secret);
    return payload;
  } catch (error) {
    console.error('Error decoding token:', error);
    return null;
  }
}

/**
 * Get username from stored token.
 */
export function getUsername(): string | null {
  const token = getToken();
  if (!token) return null;

  try {
    // Decode JWT without verification (for display only)
    const base64Url = token.split('.')[1];
    const base64 = base64Url.replace(/-/g, '+').replace(/_/g, '/');
    const jsonPayload = decodeURIComponent(
      atob(base64)
        .split('')
        .map((c) => '%' + ('00' + c.charCodeAt(0).toString(16)).slice(-2))
        .join('')
    );
    const payload = JSON.parse(jsonPayload);
    return payload.username || null;
  } catch (error) {
    console.error('Error getting username from token:', error);
    return null;
  }
}
