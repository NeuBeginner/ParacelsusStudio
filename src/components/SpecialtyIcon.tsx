import {
  Activity,
  Baby,
  Bone,
  Brain,
  Bug,
  Camera,
  CircleDot,
  ClipboardList,
  Droplet,
  Droplets,
  Dumbbell,
  Ear,
  Eye,
  Fingerprint,
  FlaskConical,
  Gauge,
  Heart,
  HeartPulse,
  Layers,
  Microscope,
  Pill,
  Scan,
  ScanLine,
  Scissors,
  Shield,
  Smile,
  Stethoscope,
  Syringe,
  TestTube2,
  User,
  UserCheck,
  Users,
  Waves,
  Wind,
} from 'lucide-react';
import type { MedicalSpecialty } from '../types';

interface SpecialtyIconProps {
  name: MedicalSpecialty['iconName'];
  className?: string;
}

export function SpecialtyIcon({ name, className = 'w-[18px] h-[18px]' }: SpecialtyIconProps) {
  const props = { className, strokeWidth: 1.75 };
  switch (name) {
    case 'stethoscope':
      return <Stethoscope {...props} />;
    case 'heart-pulse':
      return <HeartPulse {...props} />;
    case 'pill':
      return <Pill {...props} />;
    case 'brain':
      return <Brain {...props} />;
    case 'flask':
      return <FlaskConical {...props} />;
    case 'wind':
      return <Wind {...props} />;
    case 'droplets':
      return <Droplets {...props} />;
    case 'bone':
      return <Bone {...props} />;
    case 'shield':
      return <Shield {...props} />;
    case 'droplet':
      return <Droplet {...props} />;
    case 'bug':
      return <Bug {...props} />;
    case 'scissors':
      return <Scissors {...props} />;
    case 'activity':
      return <Activity {...props} />;
    case 'scan':
      return <Scan {...props} />;
    case 'layers':
      return <Layers {...props} />;
    case 'eye':
      return <Eye {...props} />;
    case 'ear':
      return <Ear {...props} />;
    case 'smile':
      return <Smile {...props} />;
    case 'fingerprint':
      return <Fingerprint {...props} />;
    case 'waves':
      return <Waves {...props} />;
    case 'heart':
      return <Heart {...props} />;
    case 'circle-dot':
      return <CircleDot {...props} />;
    case 'microscope':
      return <Microscope {...props} />;
    case 'user-check':
      return <UserCheck {...props} />;
    case 'baby':
      return <Baby {...props} />;
    case 'users':
      return <Users {...props} />;
    case 'user':
      return <User {...props} />;
    case 'test-tube':
      return <TestTube2 {...props} />;
    case 'scan-line':
      return <ScanLine {...props} />;
    case 'gauge':
      return <Gauge {...props} />;
    case 'camera':
      return <Camera {...props} />;
    case 'syringe':
      return <Syringe {...props} />;
    case 'dumbbell':
      return <Dumbbell {...props} />;
    case 'clipboard':
      return <ClipboardList {...props} />;
  }
}
