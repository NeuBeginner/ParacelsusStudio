export type ModelKey = 'e4b-cpu' | '26b-cpu' | 'e4b' | '26b';

export type ThemeId = 'teal' | 'blue' | 'gray' | 'dark';

export interface ModelOption {
  key: ModelKey;
  label: string;
  shortLabel: string;
  compute: string;
  supportsImages: boolean;
  supportsAudio: boolean;
  description: string;
}

export interface DicomMeta {
  modality: string;
  body_part: string;
  rows: number;
  columns: number;
  slice_thickness: string;
}

export interface ImageAttachment {
  id: string;
  name: string;
  dataUrl: string;
  width?: number;
  height?: number;
  dicomMeta?: DicomMeta | null;
}

export interface AudioAttachment {
  id: string;
  name: string;
  dataUrl: string;
  durationSec?: number;
}

export interface TokenUsage {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  thinking?: string;
  images?: ImageAttachment[];
  audios?: AudioAttachment[];
  usage?: TokenUsage;
  createdAt: number;
  isStreaming?: boolean;
  statusText?: string;
  error?: string;
}

export interface ConsultationSession {
  id: string;
  title: string;
  specialtyId: string | null;
  specialtyName: string | null;
  profileTitle: string | null;
  messages: ChatMessage[];
  createdAt: number;
  updatedAt: number;
}

export interface WarmupStatus {
  model: string;
  state: 'idle' | 'warming' | 'ready' | 'error';
  progress: number;
  stage: string;
  detail: string;
  gpu?: string;
  started_at?: number;
  updated_at?: number;
  step?: number;
  total_steps?: number;
}

export interface ModelSettings {
  model: ModelKey;
  enableThinking: boolean;
  temperature: number;
  maxTokens: number;
}

export interface VersionRecord {
  version: string;
  appliedAt: number;
  notes: string;
}

export interface VersionState {
  currentVersion: string;
  buildDate: string;
  lastUpgradedAt: number | null;
  history: VersionRecord[];
}

export type ProfileCategoryId =
  | 'therapeutic'
  | 'surgical'
  | 'specialized'
  | 'age-based'
  | 'diagnostics'
  | 'other';

export interface MedicalSpecialty {
  id: string;
  profileId: ProfileCategoryId;
  name: string;
  description: string;
  iconName:
    | 'stethoscope'
    | 'heart-pulse'
    | 'pill'
    | 'brain'
    | 'flask'
    | 'wind'
    | 'droplets'
    | 'bone'
    | 'shield'
    | 'droplet'
    | 'bug'
    | 'scissors'
    | 'activity'
    | 'scan'
    | 'layers'
    | 'eye'
    | 'ear'
    | 'smile'
    | 'fingerprint'
    | 'waves'
    | 'heart'
    | 'circle-dot'
    | 'microscope'
    | 'user-check'
    | 'baby'
    | 'users'
    | 'user'
    | 'test-tube'
    | 'scan-line'
    | 'gauge'
    | 'camera'
    | 'syringe'
    | 'dumbbell'
    | 'clipboard';
  keywords: string[];
  intakeHint: string;
  starterPrompts: string[];
}

export interface MedicalProfileCategory {
  id: ProfileCategoryId;
  number: string;
  shortLabel: string;
  title: string;
  description: string;
  specialties: MedicalSpecialty[];
}
