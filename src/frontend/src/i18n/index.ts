import i18next from "i18next";
import { initReactI18next } from "react-i18next";
import LanguageDetector from "i18next-browser-languagedetector";

// Namespaced English base + French, Japanese, Korean, and Indonesian draft
// translations.
// Non-English files start as machine-drafted strings pending native review.
import enCommon from "./locales/en/common.json";
import enSettings from "./locales/en/settings.json";
import enDashboard from "./locales/en/dashboard.json";
import enOnboarding from "./locales/en/onboarding.json";
import enActivity from "./locales/en/activity.json";
import enMappings from "./locales/en/mappings.json";
import enAbout from "./locales/en/about.json";
import enModals from "./locales/en/modals.json";

import frCommon from "./locales/fr/common.json";
import frSettings from "./locales/fr/settings.json";
import frDashboard from "./locales/fr/dashboard.json";
import frOnboarding from "./locales/fr/onboarding.json";
import frActivity from "./locales/fr/activity.json";
import frMappings from "./locales/fr/mappings.json";
import frAbout from "./locales/fr/about.json";
import frModals from "./locales/fr/modals.json";

import jaCommon from "./locales/ja/common.json";
import jaSettings from "./locales/ja/settings.json";
import jaDashboard from "./locales/ja/dashboard.json";
import jaOnboarding from "./locales/ja/onboarding.json";
import jaActivity from "./locales/ja/activity.json";
import jaMappings from "./locales/ja/mappings.json";
import jaAbout from "./locales/ja/about.json";
import jaModals from "./locales/ja/modals.json";

import koCommon from "./locales/ko/common.json";
import koSettings from "./locales/ko/settings.json";
import koDashboard from "./locales/ko/dashboard.json";
import koOnboarding from "./locales/ko/onboarding.json";
import koActivity from "./locales/ko/activity.json";
import koMappings from "./locales/ko/mappings.json";
import koAbout from "./locales/ko/about.json";
import koModals from "./locales/ko/modals.json";

import idCommon from "./locales/id/common.json";
import idSettings from "./locales/id/settings.json";
import idDashboard from "./locales/id/dashboard.json";
import idOnboarding from "./locales/id/onboarding.json";
import idActivity from "./locales/id/activity.json";
import idMappings from "./locales/id/mappings.json";
import idAbout from "./locales/id/about.json";
import idModals from "./locales/id/modals.json";

export const SUPPORTED_LANGUAGES = ["en", "fr", "ja", "ko", "id"] as const;
export type SupportedLanguage = (typeof SUPPORTED_LANGUAGES)[number];

export const NAMESPACES = [
  "common",
  "settings",
  "dashboard",
  "onboarding",
  "activity",
  "mappings",
  "about",
  "modals",
] as const;

export const DEFAULT_NAMESPACE = "common";

const resources = {
  en: {
    common: enCommon,
    settings: enSettings,
    dashboard: enDashboard,
    onboarding: enOnboarding,
    activity: enActivity,
    mappings: enMappings,
    about: enAbout,
    modals: enModals,
  },
  fr: {
    common: frCommon,
    settings: frSettings,
    dashboard: frDashboard,
    onboarding: frOnboarding,
    activity: frActivity,
    mappings: frMappings,
    about: frAbout,
    modals: frModals,
  },
  ja: {
    common: jaCommon,
    settings: jaSettings,
    dashboard: jaDashboard,
    onboarding: jaOnboarding,
    activity: jaActivity,
    mappings: jaMappings,
    about: jaAbout,
    modals: jaModals,
  },
  ko: {
    common: koCommon,
    settings: koSettings,
    dashboard: koDashboard,
    onboarding: koOnboarding,
    activity: koActivity,
    mappings: koMappings,
    about: koAbout,
    modals: koModals,
  },
  id: {
    common: idCommon,
    settings: idSettings,
    dashboard: idDashboard,
    onboarding: idOnboarding,
    activity: idActivity,
    mappings: idMappings,
    about: idAbout,
    modals: idModals,
  },
} as const;

i18next
  .use(LanguageDetector)
  .use(initReactI18next)
  .init({
    resources,
    // Detect from navigator.language (and persisted choice, once #577 wires
    // localStorage), falling back to English. Region subtags like "fr-FR" and
    // script subtags like "ja-JP" resolve to their base via load: "languageOnly".
    fallbackLng: "en",
    supportedLngs: SUPPORTED_LANGUAGES as unknown as string[],
    load: "languageOnly",
    ns: NAMESPACES as unknown as string[],
    defaultNS: DEFAULT_NAMESPACE,
    interpolation: {
      // React already escapes values, so i18next must not double-escape.
      escapeValue: false,
    },
    detection: {
      order: ["localStorage", "navigator"],
      caches: ["localStorage"],
    },
    returnNull: false,
    // Empty translations intentionally hide labels (e.g. the French donut).
    // Keep that behavior when i18next 27 otherwise falls back to English.
    returnEmptyString: true,
    // Resources are bundled and initialized synchronously, so no async load
    // gate is needed. Disabling Suspense also keeps the class-based
    // ErrorBoundary (which renders via withTranslation) safe.
    react: {
      useSuspense: false,
    },
  });

// In the desktop app, keep the native menu (built in the Electron main process,
// outside react-i18next) in sync with the renderer's language. The renderer is
// the source of truth — it detects and persists the choice via localStorage —
// and pushes the resolved base language to the main process, which persists it
// and rebuilds the app/tray menus. The web build has no electronAPI, so this is
// a guarded no-op there.
const syncMenuLanguage = () => {
  const language = i18next.resolvedLanguage;
  if (language) {
    window.electronAPI?.setLanguage?.(language);
  }
};

i18next.on("languageChanged", syncMenuLanguage);
// Assert the initially detected language once at startup (the main process
// built its menu from the last persisted value before the renderer loaded).
syncMenuLanguage();

export default i18next;
