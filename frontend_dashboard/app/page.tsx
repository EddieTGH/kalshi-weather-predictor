'use client';

import { useEffect, useState } from 'react';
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
import { BotExecutionForm } from '@/components/dashboard/BotExecutionForm';
import { PositionsTabs } from '@/components/dashboard/PositionsTabs';

// SWR fetcher function
const fetcher = () => {};

export default function Home() {
  const router = useRouter();
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
    if (!isAuthenticated()) {
      router.push('/login');
    }
  }, [router]);

  // Prevent hydration mismatch by not rendering until client-side
  if (!mounted) {
    return null;
  }

  if (!isAuthenticated()) {
    return null;
  }

  return (
    <SWRConfig value={{ fetcher, shouldRetryOnError: false }}>
      <div className="min-h-screen bg-gray-50">
        <Header />
        <main className="container mx-auto px-4 py-8 space-y-8">
          {/* Bot Execution Form */}
          <div className="grid grid-cols-1 gap-6">
            <BotExecutionForm />
          </div>

          {/* Positions Tabs */}
          <div className="grid grid-cols-1 gap-6">
            <PositionsTabs />
          </div>

          {/* Top Row: Current Data */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <ObservationCard />
            <PredictionCard />
            <PnLCard />
          </div>

          {/* Middle Row: Positions and Signals - COMMENTED OUT */}
          {/* <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <PositionsTable />
            <SignalsTable />
          </div> */}

          {/* Bottom Row: Logs - COMMENTED OUT */}
          {/* <div className="grid grid-cols-1 gap-6">
            <LogsViewer />
          </div> */}
        </main>
      </div>
    </SWRConfig>
  );
}
