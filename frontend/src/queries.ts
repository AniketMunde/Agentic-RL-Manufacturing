import { useQuery } from '@tanstack/react-query'
import { api } from './api'
export const useHealth = () => useQuery({ queryKey: ['health'], queryFn: ({ signal }) => api.health(signal), retry: false, refetchInterval: 5000 })
export const useEvidence = () => useQuery({ queryKey: ['evidence'], queryFn: ({ signal }) => api.evidence(signal), staleTime: Infinity, retry: false })
export const useCatalog = () => useQuery({ queryKey: ['catalog'], queryFn: ({ signal }) => api.catalog(signal), staleTime: Infinity, retry: false })
export const useProfiles = () => useQuery({ queryKey: ['profiles'], queryFn: ({ signal }) => api.profiles(signal), staleTime: 30000, retry: false })
