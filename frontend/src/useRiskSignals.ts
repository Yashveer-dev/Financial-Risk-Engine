import { useState, useEffect } from 'react';

export interface GeoRiskPin {
  id: string;
  source: string;
  headline: string;
  entity: string;
  country: string;
  city: string;
  lat: number;
  lng: number;
  impactScore: number;
  sentiment: number;
  scoringEngine?: string;
  category: "Geopolitical" | "Credit Event" | "Macroeconomic" | "Merger/Acquisition" | "Product Launch";
}

interface RawSignal {
  source?: string;
  headline_or_text?: string;
  entity_mentioned?: string;
  scoring_engine?: string;
  geolocation?: {
    city?: string;
    country?: string;
    latitude?: number;
    longitude?: number;
  };
  impact_score?: number;
  sentiment_score?: number;
  event_classification?: string;
}

const FALLBACK_SIGNALS: GeoRiskPin[] = [
  {
    id: 'fallback-0',
    source: 'MarketWatch Benchmark',
    headline: 'Silicon Valley Bank faces severe deposit run as credit default swaps surge to 10-year highs following liquidity shortfall.',
    entity: 'Silicon Valley Bank',
    country: 'United States',
    city: 'Santa Clara',
    lat: 37.3541,
    lng: -121.9552,
    impactScore: 10,
    sentiment: -0.75,
    scoringEngine: 'financial_lexicon',
    category: 'Credit Event',
  },
  {
    id: 'fallback-1',
    source: 'Reuters Benchmark',
    headline: 'Federal Reserve unexpected rate hike of 75 bps causes sharp downturn across global bond yields and sovereign debt markets.',
    entity: 'Federal Reserve',
    country: 'United States',
    city: 'Washington D.C.',
    lat: 38.9072,
    lng: -77.0369,
    impactScore: 10,
    sentiment: -0.63,
    scoringEngine: 'financial_lexicon',
    category: 'Credit Event',
  },
  {
    id: 'fallback-2',
    source: 'Bloomberg Benchmark',
    headline: 'Credit Suisse emergency AT1 bond wipeout triggers European Central Bank scrutiny across Frankfurt and Zurich banking groups.',
    entity: 'Credit Suisse',
    country: 'Switzerland',
    city: 'Zurich',
    lat: 47.3769,
    lng: 8.5417,
    impactScore: 10,
    sentiment: -0.9,
    scoringEngine: 'financial_lexicon',
    category: 'Credit Event',
  },
  {
    id: 'fallback-3',
    source: 'Financial Times Benchmark',
    headline: 'Middle East maritime escalations in the Red Sea trigger oil supply bottlenecks and global shipping pauses.',
    entity: 'Red Sea Corridor',
    country: 'Red Sea Corridor',
    city: 'Bab-el-Mandeb',
    lat: 12.5833,
    lng: 43.3333,
    impactScore: 8,
    sentiment: -0.25,
    scoringEngine: 'financial_lexicon',
    category: 'Geopolitical',
  },
  {
    id: 'fallback-4',
    source: 'Economic Times Benchmark',
    headline: 'Reserve Bank of India warns of unsecured retail credit strain and tightens risk-weighted asset ratios for NBFC lenders.',
    entity: 'Reserve Bank of India',
    country: 'India',
    city: 'Mumbai',
    lat: 19.076,
    lng: 72.8777,
    impactScore: 9,
    sentiment: -0.5,
    scoringEngine: 'financial_lexicon',
    category: 'Credit Event',
  },
  {
    id: 'fallback-5',
    source: 'Nikkei Asia Benchmark',
    headline: 'Taiwan TSMC partners with global automaker to unveil next-generation 2nm semiconductor plant ahead of schedule.',
    entity: 'TSMC',
    country: 'Taiwan',
    city: 'Hsinchu',
    lat: 24.78,
    lng: 120.997,
    impactScore: 4,
    sentiment: 0.48,
    scoringEngine: 'financial_lexicon',
    category: 'Product Launch',
  },
];

const API_BASE = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_URL || 'http://localhost:8000';

export function useRiskSignals() {
  const [pins, setPins] = useState<GeoRiskPin[]>(FALLBACK_SIGNALS);
  const [loading, setLoading] = useState<boolean>(true);

  useEffect(() => {
    let mounted = true;
    const fetchSignals = async () => {
      try {
        const response = await fetch(`${API_BASE.replace(/\/$/, '')}/api/signals?mode=live`);
        if (!response.ok) {
          throw new Error('Failed to fetch risk signals');
        }
        const data: RawSignal[] = await response.json();
        if (!mounted || !Array.isArray(data) || data.length === 0) return;

        const mappedPins: GeoRiskPin[] = data.map((item, index) => ({
          id: `pin-${index}`,
          source: item.source || 'Financial Wire',
          headline: item.headline_or_text || '',
          entity: item.entity_mentioned || 'Market Broad',
          country: item.geolocation?.country || 'Global',
          city: item.geolocation?.city || 'Global Hub',
          lat: item.geolocation?.latitude ?? 0,
          lng: item.geolocation?.longitude ?? 0,
          impactScore: item.impact_score ?? 5,
          sentiment: item.sentiment_score ?? 0,
          scoringEngine: item.scoring_engine || 'financial_lexicon',
          category: (item.event_classification as GeoRiskPin['category']) || 'Macroeconomic',
        }));

        setPins(mappedPins);
      } catch {
        // Keep embedded benchmark signals active when running standalone without local backend
      } finally {
        if (mounted) setLoading(false);
      }
    };

    fetchSignals();
    const interval = setInterval(fetchSignals, 30000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  return { pins, loading };
}
