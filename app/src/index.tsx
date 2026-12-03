import React, { useState, useEffect, useRef, useMemo } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Play,
  CheckCircle,
  ChevronRight,
  RefreshCw,
  Brain,
  Save,
  RotateCcw,
  Loader2,
  AlertCircle,
  CheckSquare,
  Square,
  Info,
  FileText,
  ShieldCheck,
  UserCheck,
  Sparkles,
  ClipboardList
} from 'lucide-react';
import iso6391 from 'iso-639-1';
import confetti from 'canvas-confetti';

// --- CONSTANTS ---

const EMOTIONS = [
  'Amusement',
  'Anger',
  'Awe',
  'Contempt',
  'Disgust',
  'Embarrassment',
  'Fear',
  'Happiness',
  'Interest',
  'Pride',
  'Sadness',
  'Shame',
  'Surprise',
];

const INSTRUCTIONS_LIST = [
  "Please use a computer (not a phone/tablet).",
  "Maximize your browser window to full screen.",
  "Sit in a quiet place and minimize distractions.",
  "Use your first instinct, but don’t rush (up to ~60 seconds per face).",
  "You may take a short 5min break if needed."
];

const LANGUAGE_LIST = iso6391.getAllNames().sort();
const GENDER_OPTIONS = ['Male', 'Female', 'Non-Binary'];

const AQ_OPTIONS = [
  "Definitely Agree",
  "Slightly Agree",
  "Slightly Disagree",
  "Definitely Disagree"
];

const AQ_QUESTIONS = [
  "I prefer to do things with others rather than on my own.",
  "I prefer to do things the same way over and over again.",
  "If I try to imagine something, I find it very easy to create a picture in my mind.",
  "I frequently get so strongly absorbed in one thing that I lose sight of other things.",
  "I often notice small sounds when others do not.",
  "I usually notice car number plates or similar strings of information.",
  "Other people frequently tell me that what I’ve said is impolite, even though I think it is polite.",
  "When I’m reading a story, I can easily imagine what the characters might look like.",
  "I am fascinated by dates.",
  "In a social group, I can easily keep track of several different people’s conversations.",
  "I find social situations easy.",
  "I tend to notice details that others do not.",
  "I would rather go to a library than a party.",
  "I find making up stories easy.",
  "I find myself drawn more strongly to people than to things.",
  "I tend to have very strong interests which I get upset about if I can’t pursue.",
  "I enjoy social chit-chat.",
  "When I talk, it isn’t always easy for others to get a word in edgeways.",
  "I am fascinated by numbers.",
  "When I’m reading a story, I find it difficult to work out the characters’ intentions.",
  "I don’t particularly enjoy reading fiction.",
  "I find it hard to make new friends.",
  "I notice patterns in things all the time.",
  "I would rather go to the theatre than a museum.",
  "It does not upset me if my daily routine is disturbed.",
  "I frequently find that I don’t know how to keep a conversation going.",
  "I find it easy to “read between the lines” when someone is talking to me.",
  "I usually concentrate more on the whole picture, rather than the small details.",
  "I am not very good at remembering phone numbers.",
  "I don’t usually notice small changes in a situation, or a person’s appearance.",
  "I know how to tell if someone listening to me is getting bored.",
  "I find it easy to do more than one thing at once.",
  "When I talk on the phone, I’m not sure when it’s my turn to speak.",
  "I enjoy doing things spontaneously.",
  "I am often the last to understand the point of a joke.",
  "I find it easy to work out what someone is thinking or feeling just by looking at their face.",
  "If there is an interruption, I can switch back to what I was doing very quickly.",
  "I am good at social chit-chat.",
  "People often tell me that I keep going on and on about the same thing.",
  "When I was young, I used to enjoy playing games involving pretending with other children.",
  "I like to collect information about categories of things (e.g. types of car, types of bird, types of train, types of plant, etc.).",
  "I find it difficult to imagine what it would be like to be someone else.",
  "I like to plan any activities I participate in carefully.",
  "I enjoy social occasions.",
  "I find it difficult to work out people’s intentions.",
  "New situations make me anxious.",
  "I enjoy meeting new people.",
  "I am a good diplomat.",
  "I am not very good at remembering people’s date of birth.",
  "I find it very easy to play games with children that involve pretending."
];

// --- TYPES ---

interface InitParams {
  firstName: string;
  lastName: string;
  age: string;
  gender: string;
  firstLanguage: string;
  // Consent
  consentName: string;
  isUnder18: boolean;
  guardianName: string; 
}

interface ImageAsset {
  id: string;
  emotion: string;
  generation: number;
  src: string;
}

interface TrialResult {
  imageId: string;
  trialIndex: number;
  targetEmotion: string; 
  emotionRatings: Record<string, number>;
  authenticity: number;
  imagePathname?: string;
  imageResponseTimeSeconds?: number;
}

interface AQData {
    // SubjectIdentifier removed
    answers: Record<number, string>; // Index -> Option String
}

interface SessionState {
  config: InitParams;
  status: 'CONFIG' | 'CONSENT' | 'INSTRUCTIONS' | 'RUNNING' | 'PART1_COMPLETE' | 'AQ_FORM' | 'FINISHED';
  currentTrialIndex: number;
  globalQueue: ImageAsset[];
  emotionRatings: Record<string, Record<string, number>>;
  authenticityRatings: Record<string, number>;
  history: TrialResult[];
  participantId: number | null; 
  aqData: AQData;
}

// --- HELPERS ---

const triggerConfetti = () => {
    const duration = 2000;
    const animationEnd = Date.now() + duration;
    const defaults = { startVelocity: 30, spread: 360, ticks: 60, zIndex: 100 };

    const randomInRange = (min: number, max: number) => Math.random() * (max - min) + min;

    const interval: any = setInterval(function() {
    const timeLeft = animationEnd - Date.now();

    if (timeLeft <= 0) {
        return clearInterval(interval);
    }

    const particleCount = 50 * (timeLeft / duration);
    // since particles fall down, start a bit higher than random
    confetti({ ...defaults, particleCount, origin: { x: randomInRange(0.1, 0.3), y: Math.random() - 0.2 } });
    confetti({ ...defaults, particleCount, origin: { x: randomInRange(0.7, 0.9), y: Math.random() - 0.2 } });
    }, 250);
};

// Fisher-Yates Shuffle
const shuffleArray = <T,>(arr: T[]): T[] => {
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
};

const generateGlobalImagePool = (): ImageAsset[] => {
    const assets: ImageAsset[] = [];
    const GENERATIONS_PER_EMOTION = 4;

    EMOTIONS.forEach(emotion => {
        for (let i = 1; i <= GENERATIONS_PER_EMOTION; i++) {
            const id = `${emotion}_${i}`;
            const src = `/images/${emotion.toLowerCase()}/${i}.png`;
            assets.push({
                id,
                emotion,
                generation: i,
                src
            });
        }
    });

    return shuffleArray(assets);
};

const defaultParams: InitParams = {
  firstName: '',
  lastName: '',
  age: '',
  gender: '',
  firstLanguage: '',
  consentName: '',
  isUnder18: false,
  guardianName: ''
};

// --- API FUNCTIONS ---

const checkParticipantExists = async (firstName: string, lastName: string): Promise<boolean> => {
    try {
        const res = await fetch('/api/save-results', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ 
                action: 'check_id', 
                firstName,
                lastName
            }),
        });
        
        if (!res.ok) return false; 
        const data = await res.json();
        return !!data.exists;
    } catch (err) {
        console.error('Network error checking ID', err);
        throw err;
    }
};

const registerParticipant = async (config: InitParams): Promise<number | null> => {
    try {
      const res = await fetch('/api/save-results', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            action: 'init',
            firstName: config.firstName,
            lastName: config.lastName,
            age: config.age,
            gender: config.gender,
            firstLanguage: config.firstLanguage,
            consentSignedBy: config.consentName,
            isMinor: config.isUnder18,
            guardianName: config.guardianName
          }),
      });

      if (!res.ok) return null;
      const data = await res.json();
      return data.newParticipantId; 
    } catch (err) {
      console.error('Failed to register participant', err);
      return null;
    }
  };

const saveTrialToServer = async (
    pId: number,
    payload: {
      action: string;
      [key: string]: any; 
    }
  ) => {
    try {
      fetch('/api/save-results', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
              participantId: pId,
              ...payload
          }),
      }).catch(err => console.error('Background save failed:', err));
    } catch (err) {
      console.error('Failed to trigger save', err);
    }
  };


// --- CONFIG SCREEN ---

interface ConfigScreenProps {
  params: InitParams;
  setParams: (p: InitParams) => void;
  onNext: () => void;
  hasSavedSession: boolean;
  onResume: () => void;
  isProcessing: boolean;
  setIsProcessing: (b: boolean) => void;
}

const ConfigScreen: React.FC<ConfigScreenProps> = ({
  params,
  setParams,
  onNext,
  hasSavedSession,
  onResume,
  isProcessing,
  setIsProcessing
}) => {
  const [fieldErrors, setFieldErrors] = useState({
      firstName: '',
      lastName: '',
      age: '',
      gender: '',
      firstLanguage: ''
  });
  
  const [generalError, setGeneralError] = useState<string | null>(null);

  const getSavedName = () => {
    try {
        const s = localStorage.getItem('facespace_state');
        if (s) {
            const data = JSON.parse(s);
            const conf = data.config;
            if(conf) return `${conf.firstName} ${conf.lastName}`;
        }
    } catch (e) { return 'Unknown'; }
    return 'Unknown';
  };

  const handleNextClick = async () => {
    setGeneralError(null);
    const newFieldErrors = { firstName: '', lastName: '', age: '', gender: '', firstLanguage: '' };
    let hasFieldError = false;

    if (!params.firstName.trim()) { newFieldErrors.firstName = 'Required'; hasFieldError = true; }
    if (!params.lastName.trim()) { newFieldErrors.lastName = 'Required'; hasFieldError = true; }
    if (!params.age.trim()) { newFieldErrors.age = 'Required'; hasFieldError = true; }
    if (!params.gender) { newFieldErrors.gender = 'Required'; hasFieldError = true; }
    if (!params.firstLanguage) { newFieldErrors.firstLanguage = 'Required'; hasFieldError = true; }

    setFieldErrors(newFieldErrors);
    if (hasFieldError) return;

    setIsProcessing(true);
    try {
        const exists = await checkParticipantExists(params.firstName, params.lastName);
        if (exists) {
            setGeneralError(`Participant "${params.firstName} ${params.lastName}" already exists.`);
            setIsProcessing(false);
            return;
        }
    } catch (err) {
        setGeneralError("Network error. Please check your connection.");
        setIsProcessing(false);
        return;
    }
    
    onNext();
  };

  const getInputClass = (error?: string) => `
    w-full px-4 py-2 border rounded-lg text-sm focus:outline-none focus:ring-2 
    ${error ? 'border-red-400 focus:ring-red-200 bg-red-50' : 'border-gray-200 focus:ring-indigo-500 bg-white'}
  `;

  return (
    <div className="max-w-md w-full bg-white p-8 rounded-xl shadow-lg border border-gray-100 mx-auto mt-12">
      <div className="flex items-center gap-3 mb-6 border-b pb-4">
        <Brain className="text-indigo-600 w-8 h-8" />
        <div>
          <h2 className="text-2xl font-bold text-gray-800">Participant Details</h2>
          <p className="text-xs text-gray-500">Please enter demographic information.</p>
        </div>
      </div>

      {hasSavedSession && (
        <div className="mb-6 p-4 bg-indigo-50 border border-indigo-100 rounded-lg flex flex-col gap-3">
          <div className="flex items-start gap-3">
            <Save className="text-indigo-600 mt-1" size={20} />
            <div>
              <h3 className="font-semibold text-indigo-900">Session Found</h3>
              <p className="text-sm text-indigo-700">
                A previous session was found for <strong>{getSavedName()}</strong>.
              </p>
            </div>
          </div>
          <button
            onClick={onResume}
            className="w-full bg-white text-indigo-700 border border-indigo-200 hover:bg-indigo-50 font-semibold py-2 rounded shadow-sm flex items-center justify-center gap-2 transition"
          >
            <RotateCcw size={16} />
            Resume Session
          </button>
        </div>
      )}

      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-4">
            <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">First Name</label>
            <input
                type="text"
                value={params.firstName}
                onChange={(e) => setParams({ ...params, firstName: e.target.value })}
                className={getInputClass(fieldErrors.firstName)}
                disabled={isProcessing}
            />
            </div>
            <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Last Name</label>
            <input
                type="text"
                value={params.lastName}
                onChange={(e) => setParams({ ...params, lastName: e.target.value })}
                className={getInputClass(fieldErrors.lastName)}
                disabled={isProcessing}
            />
            </div>
        </div>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Age</label>
            <input
              type="number"
              min="18"
              max="99"
              value={params.age}
              onChange={(e) => setParams({ ...params, age: e.target.value })}
              className={getInputClass(fieldErrors.age)}
              disabled={isProcessing}
            />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Gender</label>
             <select
              value={params.gender}
              onChange={(e) => setParams({ ...params, gender: e.target.value })}
              className={getInputClass(fieldErrors.gender)}
              disabled={isProcessing}
            >
                <option value="">Select...</option>
                {GENDER_OPTIONS.map(g => (<option key={g} value={g}>{g}</option>))}
            </select>
          </div>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">First Language</label>
          <select
            value={params.firstLanguage}
            onChange={(e) => setParams({ ...params, firstLanguage: e.target.value })}
            className={getInputClass(fieldErrors.firstLanguage)}
            disabled={isProcessing}
          >
               <option value="">Select Language...</option>
               {LANGUAGE_LIST.map(lang => (<option key={lang} value={lang}>{lang}</option>))}
          </select>
        </div>

        {generalError && (
          <div className="flex items-start gap-2 p-3 bg-red-50 border border-red-100 rounded-lg text-xs text-red-700">
            <AlertCircle size={16} className="mt-[1px] flex-shrink-0" />
            <span>{generalError}</span>
          </div>
        )}

        <button
          onClick={handleNextClick}
          disabled={isProcessing}
          className={`mt-4 w-full flex items-center justify-center gap-2 font-semibold py-2.5 rounded-lg shadow-md transition ${
            isProcessing
              ? 'bg-indigo-400 cursor-not-allowed text-white'
              : 'bg-indigo-600 hover:bg-indigo-700 text-white'
          }`}
        >
          {isProcessing ? (
            <><Loader2 className="animate-spin" size={18} /> Verifying...</>
          ) : (
            <>Next <ChevronRight size={18} /></>
          )}
        </button>
      </div>
    </div>
  );
};

// --- CONSENT SCREEN (FULL RESTORE) ---

interface ConsentScreenProps {
  params: InitParams;
  setParams: (p: InitParams) => void;
  onNext: () => void;
}

const ConsentScreen: React.FC<ConsentScreenProps> = ({ params, setParams, onNext }) => {
  const [selection, setSelection] = useState<'adult' | 'minor' | null>(null);
  const [guardianAgreed, setGuardianAgreed] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSelection = (type: 'adult' | 'minor') => {
    setSelection(type);
    if (type === 'adult') {
        setParams({ ...params, isUnder18: false });
    } else {
        setParams({ ...params, isUnder18: true });
    }
    setError(null);
  };

  const handleConsentNext = () => {
    // Validation
    if (!params.consentName.trim()) {
      setError("Please enter the participant's full name in Part 1.");
      return;
    }

    if (!selection) {
      setError("Please select one of the acceptance options in Part 1.");
      return;
    }

    if (selection === 'minor') {
      if (!params.guardianName.trim()) {
        setError("Please enter the Parent/Guardian's name in Part 2.");
        return;
      }
      if (!guardianAgreed) {
        setError("The Parent/Guardian must accept the permission in Part 2.");
        return;
      }
    }

    onNext();
  };

  return (
    // Main Container - Widescreen, Full Height
    <div className="max-w-[1400px] w-full bg-white p-8 rounded-xl shadow-xl border border-gray-100 mx-auto mt-6 flex flex-col h-[85vh]">
      
      {/* Header - Stays at top */}
      <div className="flex items-center gap-3 mb-6 border-b pb-4 flex-shrink-0">
        <FileText className="text-indigo-600 w-8 h-8" />
        <div>
          <h2 className="text-2xl font-bold text-gray-800">Informed Consent</h2>
          <p className="text-xs text-gray-500">Please review the document and provide your signature.</p>
        </div>
      </div>

      {/* 2-Column Layout */}
      <div className="flex flex-col lg:flex-row gap-8 flex-1 min-h-0">
        
        {/* LEFT COLUMN: Scrollable Consent Text (FULL TEXT RESTORED) */}
        <div className="flex-1 bg-gray-50 rounded-lg border border-gray-200 overflow-hidden flex flex-col shadow-inner">
           <div className="overflow-y-auto p-8 text-sm text-gray-700 leading-relaxed h-full">
                <h3 className="font-bold text-center text-gray-900 text-lg mb-1">INFORMED CONSENT DOCUMENT</h3>
                <p className="text-center font-semibold mb-6 text-indigo-900 border-b border-indigo-100 pb-4">
                Northeastern University, Department of Psychology<br/>
                Principal Investigator: Professor Peter Bex<br/>
                Title of Project: Psychophysical Study of Visual Perception and Eye Movement Control
                </p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Informed Consent to Participate in a Research Study</h4>
                <p className="mb-3">We are inviting you to take part in a research study. The study may take place completely in-lab, completely online or a combination of in-lab and online. The decision to participate in this research is voluntary. You do not have to participate if you do not want to. If you decide to participate, we will ask you to click “accept” at the bottom of the page and write your name. You may print or download a copy of this consent document for your records.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Why am I being asked to take part in this research study?</h4>
                <p className="mb-3">We are recruiting participants who have normal or corrected-to-normal vision, as well as participants who have conditions that may affect their visual perception and/or eye movement control. You are being recruited to provide data for a study on visual perception.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Why is this research study being done?</h4>
                <p className="mb-3">The overall goal of this research is to improve our understanding of the visual system in normal and clinical populations using psychophysics experiments, measurements, and observations. Within clinical populations, the goal of this research is to help people with disorders that affect visual perception such as central or peripheral vision loss, and/or disorders that affect eye movements. However, in order to help people with these visual disorders it is essential to build a better understanding of the visual system and perception. Our lab receives funding from the National Institutes of Health (NIH).</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">What will I be asked to do?</h4>
                <p className="mb-3">If you decide to take part in this study, we will ask you to view static or moving objects or images (e.g., on a computer screen) and may ask you to make judgments about them. For example, you may be asked to identify a letter, to read a word or sentence, to recognize a face or to report the direction of a moving target. We may measure your gaze and pupil responses while you are carrying out the tasks using an eye tracker and a recording of your eye movements may be saved for analysis.</p>
                <p className="mb-3">In some cases, we may ask you to wear 3D stereo glasses that are the same, or similar, to those worn by people at 3D theaters and for 3D televisions at home. The 3D glasses are worn in the same way as normal glasses or sunglasses.</p>
                <p className="mb-3">As ocular (eye) and psychological health conditions may affect visual perception, we may ask you to fill out scientifically established, standard questionnaires that provide a score for psychological traits such as visual well-being, autism, attention deficits, dyslexia, or depression. Some of the tests in this study may be the same, or similar, to those used as part of a routine eye exam. Any data collected as part of this study will not be used for diagnosis. However, these data may be used by the researcher(s) to assign you to the most appropriate experimental group within the study and/or to screen out participants who do not meet the inclusion criteria.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">What if I don’t meet the inclusion criteria?</h4>
                <p className="mb-3">If you do not meet the inclusion criteria and you were recruited through the Northeastern Psychology Subject Pool (Psylink platform), you will still receive the course credit for your participation in the study (rounded up to the closest hour if a two-hour study). If you were recruited by means other than the Northeastern Psylink platform, or if course credit was not indicated on the Psylink platform during sign-up, you will be compensated for the amount of time that you have participated in the study up until the point of exclusion.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">How much of my time will it take?</h4>
                <p className="mb-3">Completion time for individual experiments will vary, with an estimated duration of up to 2 hours.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Will there be any risk or discomfort to me?</h4>
                <p className="mb-3">The experiments in this study present no more risk or discomfort than routine use of a computer, television, virtual reality device or a routine eye exam. The main risk a participant may experience is eye fatigue from staring at a computer screen. Eye fatigue is a common everyday experience that can occur if you stare at your computer screen, cell phone, or television for long periods of time without looking away. If you participate in this study, you will be encouraged to take frequent breaks throughout the study to minimize the risk of eye fatigue.</p>
                <p className="mb-3">As stated above, we may ask you to fill out scientifically established, standard questionnaires that provide a score for psychological traits such as visual well-being, autism, attention deficits, dyslexia, or depression. It is possible that some of the questions in these questionnaires may trigger an emotional response in some participants. You do not have to answer a question if you do not want to. We will offer you the opportunity to read through each questionnaire before asking you to answer any of the questions. If you believe that a particular questionnaire may trigger an emotional response, you can choose not to complete that questionnaire.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Will I benefit by being in this research?</h4>
                <p className="mb-3">There will be no direct benefit to you for taking part in the study, however, the information learned from this study may help ongoing studies in the Translational Vision Laboratory that aim to develop new therapies and assessment methods for visual impairment.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Who will see the information about me?</h4>
                <p className="mb-3">The information gathered via questionnaires will be only available for the researchers involved in the study. This information will be treated confidentially to ensure the anonymity of the participants in case of a publication or presentation of the findings.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Future use of data?</h4>
                <p className="mb-3">Your de-identified information could be used for future research without additional informed consent.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">What will happen if I suffer any harm from this research?</h4>
                <p className="mb-3">No special arrangements will be made for compensation or for payment for treatment solely because of your participation in this research.</p>
                <p className="mb-3">If any of the questions in the questionnaires trigger an emotional response and you are a student at Northeastern University you can contact the Northeastern University Health and Counseling Services (617-373-2772) or visit https://www.northeastern.edu/uhcs/about-uhcs/contact-us/ for information about available resources.</p>
                <p className="mb-3">Mental health support is available for Northeastern students 24/7 through Find@Northeastern:<br/>
                1+1.877.233.9477 (U.S.)<br/>
                855-229-8797 (Canada)<br/>
                +1.781.457.7777 (International)<br/>
                By calling Find@Northeastern, you will be immediately connected with a mental health clinician who can provide in-the-moment support and recommendations for next steps. Through Find@Northeastern, students have access to a variety of services including referrals to free therapy and access to the Headspace app.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Can I stop my participation in this study?</h4>
                <p className="mb-3">Your participation in this research is completely voluntary. You do not have to participate if you do not want to, and you can refuse to answer any question. Even if you begin the study, you may quit at any time. If you do not participate or if you decide to quit, you will not lose any rights, benefits, or services that you would otherwise have.</p>
                <p className="mb-3">If you decide to quit the study after starting and you were recruited through the Northeastern Psychology Subject Pool (Psylink platform), you will still receive the course credit (rounded up to the hour) for your participation in the study up until the point that you chose to quit. If you were recruited by means other than the Northeastern Psylink platform, or if course credit was not indicated on the Psylink platform during sign-up, you will be compensated for the amount of time that you participated in the study up until the point that you chose to quit.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Who can I contact if I have questions or problems?</h4>
                <p className="mb-3">If you have any questions about this study, please contact Dr. Peter Bex, Department of Psychology, Northeastern University, 125 Nightingale, Boston MA 02115, tel: 617-373-6214, p.bex@northeastern.edu, the Principal Investigator responsible for the research.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Who can I contact about my rights as a participant?</h4>
                <p className="mb-3">If you have any questions about your rights in this research, you may contact the Northeastern University Human Subject Research Protection office: Email: IRBReview@northeastern.edu. You can also visit their website: https://research.northeastern.edu/hsrp/</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Will it cost me anything to participate?</h4>
                <p className="mb-3">There are no costs associated with participation in the study.</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Will I be paid for my participation?</h4>
                <p className="mb-3">Participants recruited through the Northeastern Psychology Subject Pool (Psylink platform) will receive course credit for their participation if this was indicated on the platform during sign-up. All other participants will be paid at a minimum hourly rate equal to the Massachusetts minimum wage ($15 per hour as of January 1st 2023).</p>
                
                <h4 className="font-bold text-gray-900 mt-4 mb-2">Is there an age limit to participate in this research?</h4>
                <p className="mb-3">You must be at least 18 years old to participate unless your parent or guardian gives permission.</p>
                
                <div className="text-xs text-gray-500 mt-6 border-t pt-4">
                    IRB# 14-09-16<br/>
                    Modification Approved 01.16.2024
                </div>
           </div>
        </div>

        {/* RIGHT COLUMN: Signatures Form (WITH RADIO BUTTONS) */}
        <div className="w-full lg:w-[450px] flex-shrink-0 flex flex-col gap-6 overflow-y-auto">
            
            {/* Part 1 */}
             <div className="bg-indigo-50 p-6 rounded-lg border border-indigo-100 shadow-sm">
                <div className="flex items-center gap-2 mb-3 text-indigo-900">
                    <UserCheck size={20} />
                    <h4 className="text-sm font-bold uppercase tracking-wide">Part 1: Participant</h4>
                </div>
                
                <div className="mb-4">
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                        Full Name of Participant
                    </label>
                    <input 
                        type="text" 
                        value={params.consentName}
                        onChange={(e) => setParams({...params, consentName: e.target.value})}
                        className="w-full px-3 py-2 border rounded-md focus:outline-none focus:ring-2 focus:ring-indigo-500 bg-white"
                        placeholder="e.g. Jane Doe"
                    />
                </div>
                
                <p className="text-xs text-gray-600 mb-4 leading-snug">
                    By selecting an option below, you confirm you have read the document on the left and agree to participate.
                </p>

                <div className="space-y-3">
                    <label className={`flex items-start gap-3 p-3 rounded border cursor-pointer transition-colors ${selection === 'adult' ? 'bg-indigo-100 border-indigo-300' : 'bg-white border-gray-200'}`}>
                        <input 
                            type="radio"
                            name="consentOption"
                            value="adult"
                            checked={selection === 'adult'} 
                            onChange={() => handleSelection('adult')}
                            className="mt-1 w-4 h-4 text-indigo-600 border-gray-300 focus:ring-indigo-500"
                        />
                        <span className="text-sm text-gray-800">I accept and confirm I am at least 18 years old.</span>
                    </label>
                    
                    <label className={`flex items-start gap-3 p-3 rounded border cursor-pointer transition-colors ${selection === 'minor' ? 'bg-indigo-100 border-indigo-300' : 'bg-white border-gray-200'}`}>
                        <input 
                            type="radio"
                            name="consentOption"
                            value="minor"
                            checked={selection === 'minor'} 
                            onChange={() => handleSelection('minor')}
                            className="mt-1 w-4 h-4 text-indigo-600 border-gray-300 focus:ring-indigo-500"
                        />
                        <span className="text-sm text-gray-800">I accept and have parent/guardian permission (Under 18).</span>
                    </label>
                </div>
             </div>

             {/* Part 2 - Only if Minor */}
             {selection === 'minor' && (
                 <div className="bg-amber-50 p-6 rounded-lg border border-amber-200 shadow-sm animate-in fade-in slide-in-from-top-2 duration-300">
                    <div className="flex items-center gap-2 mb-3 text-amber-900">
                        <ShieldCheck size={20} />
                        <h4 className="text-sm font-bold uppercase tracking-wide">Part 2: Guardian</h4>
                    </div>
                    
                    <div className="mb-4">
                        <label className="block text-sm font-medium text-gray-700 mb-1">
                            Full Name of Parent/Guardian
                        </label>
                        <input 
                            type="text" 
                            value={params.guardianName}
                            onChange={(e) => setParams({...params, guardianName: e.target.value})}
                            className="w-full px-3 py-2 border rounded-md focus:outline-none focus:ring-2 focus:ring-amber-500 bg-white"
                            placeholder="e.g. John Doe"
                        />
                    </div>

                    <label className={`flex items-start gap-3 p-3 rounded border cursor-pointer transition-colors ${guardianAgreed ? 'bg-amber-100 border-amber-300' : 'bg-white border-amber-200'}`}>
                        <input 
                            type="radio" 
                            name="guardianRadio"
                            checked={guardianAgreed} 
                            onChange={() => setGuardianAgreed(true)}
                            className="mt-1 w-4 h-4 text-amber-600 border-amber-300 focus:ring-amber-500"
                        />
                        <span className="text-sm text-gray-800">I accept and confirm I am the parent/guardian.</span>
                    </label>
                 </div>
             )}
             
             {/* Spacer to push button to bottom if content is short */}
             <div className="flex-1"></div>

             {/* Error & Action */}
             <div>
                {error && (
                    <div className="mb-4 flex items-center gap-2 p-3 bg-red-50 border border-red-100 rounded-lg text-sm text-red-700">
                        <AlertCircle size={16} className="flex-shrink-0" />
                        <span>{error}</span>
                    </div>
                )}

                <button
                    onClick={handleConsentNext}
                    className="w-full flex items-center justify-center gap-2 px-6 py-3 bg-indigo-600 text-white font-bold rounded-lg shadow-md hover:bg-indigo-700 hover:shadow-lg transition transform active:scale-95"
                >
                    Confirm Consent
                    <ChevronRight size={20} />
                </button>
             </div>
        </div>
      </div>
    </div>
  );
};

// --- INSTRUCTIONS SCREEN ---

interface InstructionsScreenProps {
  setAreInstructionsReady: (ready: boolean) => void;
}

const InstructionsScreen: React.FC<InstructionsScreenProps> = ({ setAreInstructionsReady }) => {
  const [checked, setChecked] = useState<boolean[]>(new Array(INSTRUCTIONS_LIST.length).fill(false));

  const toggleCheck = (index: number) => {
    const newChecked = [...checked];
    newChecked[index] = !newChecked[index];
    setChecked(newChecked);
  };

  useEffect(() => { setAreInstructionsReady(checked.every(Boolean)); }, [checked, setAreInstructionsReady]);

  return (
    <div className="max-w-2xl w-full bg-white p-8 rounded-xl shadow-lg border border-gray-100 mx-auto mt-12">
      <div className="flex items-center gap-3 mb-6 border-b pb-4">
        <Info className="text-indigo-600 w-8 h-8" />
        <div>
          <h2 className="text-2xl font-bold text-gray-800">Instructions</h2>
          <p className="text-xs text-gray-500">Please review and confirm below.</p>
        </div>
      </div>
      <div className="space-y-3">
        {INSTRUCTIONS_LIST.map((instruction, idx) => (
          <div key={idx} onClick={() => toggleCheck(idx)} className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer transition-all ${checked[idx] ? 'bg-green-50 border-green-200' : 'bg-white border-gray-200 hover:border-indigo-300'}`}>
            <div className={`mt-0.5 ${checked[idx] ? 'text-green-600' : 'text-gray-300'}`}>{checked[idx] ? <CheckSquare size={20} /> : <Square size={20} />}</div>
            <span className={`text-sm ${checked[idx] ? 'text-gray-800 font-medium' : 'text-gray-600'}`}>{instruction}</span>
          </div>
        ))}
      </div>
      <p className="text-center text-xs text-gray-400 mt-6 italic">Select all checkboxes above to enable the "Start Experiment" button in the top right.</p>
    </div>
  );
};

// --- PART 1 COMPLETE SCREEN ---

interface Part1CompleteScreenProps {
    onStartQuestionnaire: () => void;
}

const Part1CompleteScreen: React.FC<Part1CompleteScreenProps> = ({ onStartQuestionnaire }) => {
    return (
        <div className="max-w-xl w-full text-center p-12 bg-white rounded-xl shadow-xl border border-indigo-100 mx-auto mt-20">
            <div className="w-20 h-20 bg-indigo-50 text-indigo-600 rounded-full flex items-center justify-center mx-auto mb-6 shadow-sm">
                <Sparkles size={40} />
            </div>
            <h2 className="text-3xl font-bold text-gray-800 mb-4">Part 1 Complete!</h2>
            <p className="text-gray-600 mb-8 leading-relaxed">
                You have successfully finished the image rating task. 
                <br/><br/>
                You will now complete a brief questionnaire (approx. 10 minutes) to finish the study.
            </p>
            <button
                onClick={onStartQuestionnaire}
                className="inline-flex items-center justify-center gap-2 px-8 py-3 rounded-full bg-indigo-600 text-white font-bold shadow-lg hover:bg-indigo-700 hover:scale-105 transition-all"
            >
                Start Questionnaire
                <ChevronRight size={20} />
            </button>
        </div>
    );
};

// --- AUTISM QUESTIONNAIRE SCREEN ---

interface AutismQuestionnaireScreenProps {
    aqData: AQData;
    setAQData: (data: AQData) => void;
}

const AutismQuestionnaireScreen: React.FC<AutismQuestionnaireScreenProps> = ({ aqData, setAQData }) => {
    
    const handleAnswer = (questionIndex: number, answer: string) => {
        setAQData({
            ...aqData,
            answers: { ...aqData.answers, [questionIndex]: answer }
        });
    };

    return (
        <div className="max-w-[900px] w-full bg-white rounded-xl shadow-xl border border-gray-100 mx-auto mt-8 mb-20 overflow-hidden">
            <div className="bg-indigo-50 p-6 border-b border-indigo-100">
                <h2 className="text-2xl font-bold text-indigo-900 mb-2">AQ Questionnaire</h2>
                <div className="text-xs text-indigo-700 space-y-1">
                    <p><strong>Ages 16+</strong></p>
                    <p>IRB#: 14-09-16 | Modification Approved: 01.16.2024</p>
                </div>
            </div>

            <div className="p-8">
                <div className="space-y-8">
                    {AQ_QUESTIONS.map((question, idx) => (
                        <div key={idx} className="border-b border-gray-100 pb-6 last:border-0">
                            <p className="text-gray-800 font-medium mb-3">
                                {idx + 1}. {question}
                            </p>
                            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3">
                                {AQ_OPTIONS.map((option) => (
                                    <label 
                                        key={option} 
                                        className={`flex items-center gap-2 p-3 rounded-lg border cursor-pointer transition-all ${
                                            aqData.answers[idx] === option 
                                            ? 'bg-indigo-100 border-indigo-300 text-indigo-900 font-medium shadow-sm' 
                                            : 'bg-white border-gray-200 hover:bg-gray-50'
                                        }`}
                                    >
                                        <input 
                                            type="radio" 
                                            name={`q_${idx}`} 
                                            value={option}
                                            checked={aqData.answers[idx] === option}
                                            onChange={() => handleAnswer(idx, option)}
                                            className="w-4 h-4 text-indigo-600 focus:ring-indigo-500"
                                        />
                                        <span className="text-sm">{option}</span>
                                    </label>
                                ))}
                            </div>
                        </div>
                    ))}
                </div>
            </div>
            <div className="bg-gray-50 p-4 text-center text-xs text-gray-400">
                Please ensure all questions are answered before submitting in the top right.
            </div>
        </div>
    );
};

// --- TRIAL SCREEN ---

const SliderRow: React.FC<{ emotion: string; value: number; onChange: (val: number) => void; }> = ({ emotion, value, onChange }) => (
    <div className="flex flex-col gap-1 py-1">
        <label className="text-sm font-medium text-gray-700">{emotion}</label>
        <div>
            <input type="range" min={0} max={10} step={0.5} value={value} onChange={(e) => onChange(Number(e.target.value))} className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-indigo-600 block mb-1" />
            <div className="flex justify-between text-[10px] text-gray-400 uppercase tracking-wider px-1"><span>least</span><span>most</span></div>
        </div>
    </div>
);

interface TrialScreenProps {
  image: ImageAsset;
  currentRatings: Record<string, number>;
  currentAuthenticity: number;
  onChangeRating: (emotion: string, value: number) => void;
  onChangeAuthenticity: (value: number) => void;
}

const TrialScreen: React.FC<TrialScreenProps> = ({ image, currentRatings, currentAuthenticity, onChangeRating, onChangeAuthenticity }) => {
  const midpoint = Math.ceil(EMOTIONS.length / 2);
  const leftEmotions = EMOTIONS.slice(0, midpoint);
  const rightEmotions = EMOTIONS.slice(midpoint);

  return (
    <div className="max-w-[1500px] w-full bg-white rounded-2xl shadow-xl border border-gray-100 p-6 mx-auto mt-4">
      <div className="grid grid-cols-1 lg:grid-cols-[300px,1fr,300px] gap-8 items-start">
        <div className="flex flex-col h-full"><h3 className="text-md font-semibold text-gray-800 mb-4">Emotion Sliders</h3><div className="flex-1 overflow-y-auto pr-2 space-y-3">{leftEmotions.map((emotion) => (<SliderRow key={emotion} emotion={emotion} value={currentRatings[emotion] ?? 0} onChange={(val) => onChangeRating(emotion, val)} />))}</div></div>
        <div className="flex flex-col items-center">
          <p className="text-gray-700 text-sm font-medium mb-4 text-center max-w-lg leading-tight">Please select the emotion and authenticity level.<span className="block text-xs text-indigo-600 font-normal mt-0.5">(move at least one slider above 0)</span></p>
          <div className="w-full max-w-[450px] aspect-square bg-gray-50 rounded-2xl overflow-hidden flex items-center justify-center border-2 border-gray-100 shadow-sm mb-4"><img src={image.src} alt={image.id} className="w-full h-full object-cover" /></div>
          <div className="w-full max-w-[450px] px-4 py-3 bg-gray-50 rounded-xl border border-gray-200">
             <label className="block text-sm font-semibold text-gray-700 mb-2 text-center">Authenticity Slider</label>
            <div className="flex items-center gap-3"><span className="text-[10px] text-gray-500 font-medium uppercase tracking-wider whitespace-nowrap w-24 text-right">Inauthentic</span><input type="range" min={0} max={10} step={0.5} value={currentAuthenticity} onChange={(e) => onChangeAuthenticity(Number(e.target.value))} className="flex-1 h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-indigo-600" /><span className="text-[10px] text-gray-500 font-medium uppercase tracking-wider whitespace-nowrap w-24">Authentic</span></div>
          </div>
        </div>
        <div className="flex flex-col h-full justify-between"><div><h3 className="text-md font-semibold text-gray-800 mb-4 lg:invisible">Emotion Sliders (cont.)</h3><div className="overflow-y-auto pr-2 space-y-3">{rightEmotions.map((emotion) => (<SliderRow key={emotion} emotion={emotion} value={currentRatings[emotion] ?? 0} onChange={(val) => onChangeRating(emotion, val)} />))}</div></div></div>
      </div>
    </div>
  );
};

// --- FINISHED SCREEN ---

const FinishedScreen: React.FC<{ onClear: () => void }> = ({ onClear }) => (
    <div className="max-w-2xl w-full text-center p-12 bg-white rounded-xl shadow-xl border border-green-100 mx-auto mt-12">
      <div className="w-24 h-24 bg-green-50 text-green-600 rounded-full flex items-center justify-center mx-auto mb-6 shadow-sm"><CheckCircle size={48} /></div>
      <h2 className="text-3xl font-bold text-gray-800 mb-4">Experiment Complete</h2>
      <p className="text-gray-600 mb-8 max-w-md mx-auto">Thank you for your participation!</p>
      <div className="flex flex-col sm:flex-row gap-3 justify-center">
        <button onClick={onClear} className="inline-flex items-center justify-center gap-2 px-6 py-2 rounded-lg bg-indigo-600 text-white font-semibold shadow-md hover:bg-indigo-700 transition"><RefreshCw size={16} /> Start New Participant</button>
      </div>
    </div>
);

// --- APP ---

const App: React.FC = () => {
  const [params, setParams] = useState<InitParams>(defaultParams);
  const [status, setStatus] = useState<SessionState['status']>('CONFIG');
  
  const [globalQueue, setGlobalQueue] = useState<ImageAsset[]>([]);
  const [currentTrialIndex, setCurrentTrialIndex] = useState(0);
  
  const [emotionRatings, setEmotionRatings] = useState<Record<string, Record<string, number>>>({});
  const emotionRatingsRef = useRef(emotionRatings);
  const [authenticityRatings, setAuthenticityRatings] = useState<Record<string, number>>({});
  const [history, setHistory] = useState<TrialResult[]>([]);
  const [hasSavedSession, setHasSavedSession] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [participantId, setParticipantId] = useState<number | null>(null);
  const [areInstructionsReady, setAreInstructionsReady] = useState(false);
  
  // AQ State
  const [aqData, setAQData] = useState<AQData>({ answers: {} });

  const trialStartRef = useRef<number | null>(null);

  useEffect(() => { emotionRatingsRef.current = emotionRatings; }, [emotionRatings]);

  useEffect(() => {
    const saved = localStorage.getItem('facespace_state');
    if (saved) setHasSavedSession(true);
  }, []);

  useEffect(() => {
    if (status === 'CONFIG') return;
    const state: SessionState = { config: params, status, currentTrialIndex, globalQueue, emotionRatings, authenticityRatings, history, participantId, aqData };
    try { localStorage.setItem('facespace_state', JSON.stringify(state)); } catch (e) { console.warn('Failed to save state', e); }
  }, [params, status, currentTrialIndex, globalQueue, emotionRatings, authenticityRatings, history, participantId, aqData]);

  // --- HANDLERS ---

  const handleConfigNext = () => { setIsProcessing(false); setStatus('CONSENT'); };
  const handleConsentNext = () => setStatus('INSTRUCTIONS');

  const handleInstructionComplete = async () => {
    setIsProcessing(true);
    const newParticipantId = await registerParticipant(params);
    if (newParticipantId === null) { setIsProcessing(false); alert('Could not initialize session on server.'); return; }

    const queue = generateGlobalImagePool();
    setGlobalQueue(queue);
    setParticipantId(newParticipantId);
    setCurrentTrialIndex(0);
    setHistory([]);
    setAuthenticityRatings({});
    setEmotionRatings({});
    
    // REMOVED CONFETTI HERE

    setStatus('RUNNING');
    setIsProcessing(false);
    trialStartRef.current = performance.now();
  };

  const handleResume = () => {
    const saved = localStorage.getItem('facespace_state');
    if (!saved) return;
    try {
      const state: SessionState = JSON.parse(saved);
      setParams(state.config);
      setStatus(state.status);
      setCurrentTrialIndex(state.currentTrialIndex);
      setGlobalQueue(state.globalQueue || []);
      setEmotionRatings(state.emotionRatings || {});
      setAuthenticityRatings(state.authenticityRatings || {});
      setHistory(state.history || []);
      setParticipantId(state.participantId ?? null);
      setAQData(state.aqData || { answers: {} });
      if (state.status === 'RUNNING') trialStartRef.current = performance.now();
      setHasSavedSession(false);
    } catch (err) { console.error('Failed to resume session', err); }
  };

  const handleChangeRating = (emotion: string, value: number) => {
    const img = globalQueue[currentTrialIndex];
    if (!img) return;
    setEmotionRatings((prev) => {
      const current = prev[img.id] || {};
      return { ...prev, [img.id]: { ...current, [emotion]: value } };
    });
  };

  const handleChangeAuthenticity = (value: number) => {
    const img = globalQueue[currentTrialIndex];
    if (!img) return;
    setAuthenticityRatings((prev) => ({ ...prev, [img.id]: value }));
  };

  const advanceAfterDelay = () => {
    setIsProcessing(false);
    const isLastTrial = currentTrialIndex >= globalQueue.length - 1;

    if (!isLastTrial) {
      setCurrentTrialIndex((idx) => idx + 1);
      trialStartRef.current = performance.now();
      return;
    }
    
    // PART 1 FINISHED
    triggerConfetti(); // ADDED CONFETTI HERE
    setStatus('PART1_COMPLETE');
  };

  const handleNextImage = () => {
    const img = globalQueue[currentTrialIndex];
    if (!img) return;
    const currentAllRatings = emotionRatingsRef.current;
    const rawRatings = currentAllRatings[img.id] || {};
    const ratingsForImage: Record<string, number> = {};
    const flatPayload: Record<string, any> = {};
    EMOTIONS.forEach((em) => { const val = rawRatings[em] ?? 0; ratingsForImage[em] = val; flatPayload[em.toLowerCase()] = val; });
    const authenticity = authenticityRatings[img.id] ?? 0;
    let rtSeconds: number | undefined = undefined;
    if (typeof performance !== 'undefined' && trialStartRef.current != null) { rtSeconds = (performance.now() - trialStartRef.current) / 1000; }

    const result: TrialResult = { imageId: img.id, trialIndex: currentTrialIndex, targetEmotion: img.emotion, emotionRatings: ratingsForImage, authenticity, imagePathname: img.src, imageResponseTimeSeconds: rtSeconds };
    if (participantId) { saveTrialToServer(participantId, { action: 'trial', imagePathname: img.src, imageResponseTimeSeconds: rtSeconds, authenticity, target_emotion: img.emotion, ...flatPayload }); }
    setHistory((prev) => [...prev, result]);
    setIsProcessing(true);
    setTimeout(() => { advanceAfterDelay(); }, 200);
  };

  const handleStartQuestionnaire = () => {
      // REMOVED CONFETTI HERE
      setStatus('AQ_FORM');
  };

  const handleSubmitQuestionnaire = () => {
      if (participantId) {
          saveTrialToServer(participantId, {
              action: 'aq_form',
              answers: aqData.answers
          });
      }
      triggerConfetti();
      setStatus('FINISHED');
      localStorage.removeItem('facespace_state');
  };

  const clearAndReload = () => {
    try { localStorage.removeItem('facespace_state'); } catch (e) { console.warn(e); }
    setStatus('CONFIG');
    setParams(defaultParams);
    setCurrentTrialIndex(0);
    setGlobalQueue([]);
    setEmotionRatings({});
    setAuthenticityRatings({});
    setHistory([]);
    setHasSavedSession(false);
    setIsProcessing(false);
    setParticipantId(null);
    setAQData({ answers: {} });
    trialStartRef.current = null;
    setAreInstructionsReady(false);
  };

  const currentImage = globalQueue[currentTrialIndex];
  const currentImageId = currentImage?.id;
  const currentImageRatings = currentImageId ? (emotionRatings[currentImageId] || {}) : {};
  const canProceed = useMemo(() => Object.values(currentImageRatings).some((v) => v > 0), [currentImageRatings]);

  // AQ Validation
  const canSubmitAQ = useMemo(() => {
      const answeredCount = Object.keys(aqData.answers).length;
      return answeredCount === AQ_QUESTIONS.length;
  }, [aqData]);

  const totalImages = globalQueue.length;
  const progressStr = status === 'RUNNING' && totalImages > 0 ? `Image ${currentTrialIndex + 1} / ${totalImages}` : '';

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-white to-indigo-50 font-sans relative pb-12">
      <header className="sticky top-0 z-50 bg-white/95 backdrop-blur-sm border-b border-gray-200 shadow-sm px-8 py-2">
        <div className="max-w-[1500px] mx-auto grid grid-cols-3 items-center">
            <div className="flex items-center gap-3 justify-start">
                <div className="w-8 h-8 rounded-lg bg-indigo-600 text-white flex items-center justify-center shadow-md"><Brain size={18} /></div>
                <div><h1 className="text-lg font-bold text-gray-900 leading-tight">FaceSpace</h1><p className="text-xs text-gray-500 font-medium">Emotion Rating Task</p></div>
            </div>
            <div className="flex justify-center">
                {status === 'RUNNING' && (<div className="px-4 py-1.5 bg-indigo-50 text-indigo-700 font-semibold rounded-full text-sm border border-indigo-100">{progressStr}</div>)}
                {status === 'AQ_FORM' && (<div className="px-4 py-1.5 bg-indigo-50 text-indigo-700 font-semibold rounded-full text-sm border border-indigo-100 flex items-center gap-2"><ClipboardList size={16}/> Questionnaire</div>)}
            </div>
            <div className="flex justify-end">
                {status === 'INSTRUCTIONS' && (
                    <button onClick={handleInstructionComplete} disabled={!areInstructionsReady || isProcessing} className={`inline-flex items-center gap-2 px-5 py-2 rounded-xl text-sm font-semibold shadow-sm transition-all ${!areInstructionsReady || isProcessing ? 'bg-gray-100 text-gray-400 cursor-not-allowed' : 'bg-indigo-600 text-white hover:bg-indigo-700 hover:shadow-md'}`}>
                        {isProcessing ? <><Loader2 className="animate-spin" size={16} /> Starting...</> : <>Start Experiment <Play size={16} /></>}
                    </button>
                )}
                {status === 'RUNNING' && (
                     <button onClick={handleNextImage} disabled={isProcessing || !canProceed} className={`inline-flex items-center gap-2 px-5 py-2 rounded-xl text-sm font-semibold shadow-sm transition-all ${isProcessing || !canProceed ? 'bg-gray-100 text-gray-400 cursor-not-allowed' : 'bg-indigo-600 text-white hover:bg-indigo-700 hover:shadow-md'}`}>
                     {isProcessing ? <><Loader2 className="animate-spin" size={16} /> Saving...</> : <>NEXT <ChevronRight size={16} /></>}
                   </button>
                )}
                {status === 'AQ_FORM' && (
                     <button onClick={handleSubmitQuestionnaire} disabled={!canSubmitAQ} className={`inline-flex items-center gap-2 px-5 py-2 rounded-xl text-sm font-semibold shadow-sm transition-all ${!canSubmitAQ ? 'bg-gray-100 text-gray-400 cursor-not-allowed' : 'bg-indigo-600 text-white hover:bg-indigo-700 hover:shadow-md'}`}>
                     Submit Questionnaire <CheckCircle size={16} />
                   </button>
                )}
            </div>
        </div>
      </header>

      <main className="px-4 w-full flex justify-center">
        {status === 'CONFIG' && <ConfigScreen params={params} setParams={setParams} onNext={handleConfigNext} hasSavedSession={hasSavedSession} onResume={handleResume} isProcessing={isProcessing} setIsProcessing={setIsProcessing} />}
        {status === 'CONSENT' && <ConsentScreen params={params} setParams={setParams} onNext={handleConsentNext} />}
        {status === 'INSTRUCTIONS' && <InstructionsScreen setAreInstructionsReady={setAreInstructionsReady} />}
        {status === 'RUNNING' && globalQueue.length > 0 && <TrialScreen image={globalQueue[currentTrialIndex]} currentRatings={emotionRatings[currentImageId] || {}} currentAuthenticity={authenticityRatings[currentImageId] ?? 5} onChangeRating={handleChangeRating} onChangeAuthenticity={handleChangeAuthenticity} />}
        {status === 'PART1_COMPLETE' && <Part1CompleteScreen onStartQuestionnaire={handleStartQuestionnaire} />}
        {status === 'AQ_FORM' && <AutismQuestionnaireScreen aqData={aqData} setAQData={setAQData} />}
        {status === 'FINISHED' && <FinishedScreen onClear={clearAndReload} />}
      </main>
    </div>
  );
};

const root = createRoot(document.getElementById('root')!);
root.render(<App />);