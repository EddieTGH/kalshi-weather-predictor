'use client';

import { useEffect } from 'react';
import { useRouter } from 'next/navigation';
import { SWRConfig } from 'swr';
import { isAuthenticated } from '@/lib/auth';
import { Header } from '@/components/layout/Header';
import { ObservationCard } from '@/components/dashboard/ObservationCard';
import { PredictionCard } from '@/components/dashboard/PredictionCard';
import { PnLCard } from '@/components/dashboard/PnLCard';
import { PositionsTable } from '@/components/dashboard/PositionsTable';
import { SignalsTable } from '@/components/dashboard/SignalsTable';
import { LogsViewer } from '@/components/dashboard/LogsViewer';

// SWR fetcher function
const fetcher = () => {};

export default function Home() {
  const router = useRouter();

  useEffect(() => {
    if (!isAuthenticated()) {
      router.push('/login');
    }
  }, [router]);

  if (!isAuthenticated()) {
    return null;
  }

  return (
    <SWRConfig value={{ fetcher, shouldRetryOnError: false }}>
      <div className="min-h-screen bg-gray-50">
        <Header />
        <main className="container mx-auto px-4 py-8 space-y-8">
          {/* Top Row: Current Data */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <ObservationCard />
            <PredictionCard />
            <PnLCard />
          </div>

          {/* Middle Row: Positions and Signals */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <PositionsTable />
            <SignalsTable />
          </div>

          {/* Bottom Row: Logs */}
          <div className="grid grid-cols-1 gap-6">
            <LogsViewer />
          </div>
        </main>
      </div>
    </SWRConfig>
  );
}
