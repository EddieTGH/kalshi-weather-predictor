'use client';

import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { ActivePositions } from './ActivePositions';
import { RestingPositions } from './RestingPositions';

export function PositionsTabs() {
  return (
    <Tabs defaultValue="active" className="w-full">
      <TabsList className="grid w-full max-w-md grid-cols-2">
        <TabsTrigger value="active">Active Positions</TabsTrigger>
        <TabsTrigger value="resting">Resting Orders</TabsTrigger>
      </TabsList>
      <TabsContent value="active">
        <ActivePositions />
      </TabsContent>
      <TabsContent value="resting">
        <RestingPositions />
      </TabsContent>
    </Tabs>
  );
}
