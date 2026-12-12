import { useEffect, useRef, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import {
  getCustomerProfiles, getGeneratedCustomerRecommendations,
  getRecommendationPreferences, getSupportedCustomerProfile,
} from './api';
import type {
  CustomerProfile, CustomerProfilePage, PreferencePrediction, RecommendationPreferences,
} from './api';

type ProfileSearchState =
  | { status: 'idle' }
  | { status: 'loading'; query: string; page: number }
  | { status: 'ready'; query: string; page: number; data: CustomerProfilePage }
  | { status: 'error'; query: string; page: number };

type ExampleProfileState = 'idle' | 'loading' | 'error';
type RecommendationSource = 'saved' | 'on-demand';
type ReadyRecommendations = {
  predictions: readonly PreferencePrediction[];
  source: RecommendationSource;
};
type RecommendationState =
  | { status: 'idle' }
  | { status: 'loading'; profile: CustomerProfile }
  | { status: 'ready'; profile: CustomerProfile; data: RecommendationPreferences; source: RecommendationSource }
  | { status: 'error'; profile: CustomerProfile };

type Props = { children: (ready: ReadyRecommendations) => ReactNode };

const PROFILE_PAGE_SIZE = 10;
const ASIN_PATTERN = /^[A-Z0-9]{10}$/;

function number(value: number) {
  return new Intl.NumberFormat('en-US').format(value);
}

function profileSearchQuery(value: string): string | null {
  const query = value.trim().toLowerCase();
  return /^[a-f0-9]{0,16}$/.test(query) ? query : null;
}

function profileLabel(profile: CustomerProfile) {
  return `User ${profile.profile_ref.toUpperCase()}`;
}

function validatedPredictions(value: unknown): PreferencePrediction[] {
  if (!value || typeof value !== 'object') throw new Error('Invalid recommendation response.');
  const predictions = (value as { predictions?: unknown }).predictions;
  if (!Array.isArray(predictions) || predictions.length !== 8) throw new Error('Invalid recommendation response.');

  const productIds = new Set<string>();
  for (const [index, candidate] of predictions.entries()) {
    if (!candidate || typeof candidate !== 'object') throw new Error('Invalid recommendation response.');
    const prediction = candidate as Record<string, unknown>;
    if (prediction.rank !== index + 1
        || typeof prediction.product_id !== 'string' || !ASIN_PATTERN.test(prediction.product_id)
        || productIds.has(prediction.product_id)
        || typeof prediction.product_title !== 'string' || !prediction.product_title.trim()
        || (prediction.voc_coverage !== 'covered' && prediction.voc_coverage !== 'no_coverage')) {
      throw new Error('Invalid recommendation response.');
    }
    productIds.add(prediction.product_id);
    if (prediction.status === 'available') {
      if (typeof prediction.estimated_rating !== 'number'
          || !Number.isFinite(prediction.estimated_rating)
          || prediction.estimated_rating < 1 || prediction.estimated_rating > 5) {
        throw new Error('Invalid recommendation response.');
      }
    } else if (prediction.status === 'unavailable') {
      if (prediction.estimated_rating !== null
          || (prediction.unavailable_reason !== 'unsupported_shopper'
            && prediction.unavailable_reason !== 'unsupported_product')) {
        throw new Error('Invalid recommendation response.');
      }
    } else {
      throw new Error('Invalid recommendation response.');
    }
  }
  return predictions as PreferencePrediction[];
}

function validatedRecommendations(value: RecommendationPreferences): RecommendationPreferences {
  if (!value || typeof value !== 'object') throw new Error('Invalid recommendation response.');
  return { ...value, predictions: validatedPredictions(value) };
}

export function ProfileRecommendations({ children }: Props) {
  const [searchText, setSearchText] = useState('');
  const [profileSearch, setProfileSearch] = useState<ProfileSearchState>({ status: 'idle' });
  const [exampleProfile, setExampleProfile] = useState<ExampleProfileState>('idle');
  const [recommendations, setRecommendations] = useState<RecommendationState>({ status: 'idle' });
  const [focusSearch, setFocusSearch] = useState(false);
  const searchInput = useRef<HTMLInputElement>(null);
  const profileRequest = useRef(0);
  const exampleRequest = useRef(0);
  const recommendationRequest = useRef(0);
  const selectedProfile = recommendations.status === 'idle' ? undefined : recommendations.profile;
  const busy = profileSearch.status === 'loading' || exampleProfile === 'loading';

  useEffect(() => () => {
    profileRequest.current += 1;
    exampleRequest.current += 1;
    recommendationRequest.current += 1;
  }, []);

  useEffect(() => {
    if (focusSearch && recommendations.status === 'idle') {
      searchInput.current?.focus();
      setFocusSearch(false);
    }
  }, [focusSearch, recommendations.status]);

  async function findProfiles(query: string, page = 1) {
    const normalizedQuery = profileSearchQuery(query);
    const request = ++profileRequest.current;
    exampleRequest.current += 1;
    setExampleProfile('idle');
    if (normalizedQuery === null) {
      setProfileSearch({ status: 'error', query: '', page });
      return;
    }
    setProfileSearch({ status: 'loading', query: normalizedQuery, page });
    try {
      const data = await getCustomerProfiles(page, PROFILE_PAGE_SIZE, normalizedQuery);
      if (request === profileRequest.current) {
        setProfileSearch({ status: 'ready', query: normalizedQuery, page, data });
      }
    } catch {
      if (request === profileRequest.current) {
        setProfileSearch({ status: 'error', query: normalizedQuery, page });
      }
    }
  }

  function chooseProfile(profile: CustomerProfile) {
    profileRequest.current += 1;
    exampleRequest.current += 1;
    recommendationRequest.current += 1;
    setProfileSearch({ status: 'idle' });
    setExampleProfile('idle');
    setRecommendations({ status: 'loading', profile });
  }

  async function chooseExampleProfile() {
    const request = ++exampleRequest.current;
    profileRequest.current += 1;
    setProfileSearch({ status: 'idle' });
    setExampleProfile('loading');
    try {
      const profile = await getSupportedCustomerProfile();
      if (request === exampleRequest.current) {
        setExampleProfile('idle');
        chooseProfile(profile);
      }
    } catch {
      if (request === exampleRequest.current) setExampleProfile('error');
    }
  }

  function submitProfileSearch(event: FormEvent) {
    event.preventDefault();
    const query = profileSearchQuery(searchText);
    if (query === null) {
      profileRequest.current += 1;
      setProfileSearch({ status: 'error', query: '', page: 1 });
      return;
    }
    void findProfiles(query);
  }

  function clearProfile() {
    profileRequest.current += 1;
    exampleRequest.current += 1;
    recommendationRequest.current += 1;
    setSearchText('');
    setProfileSearch({ status: 'idle' });
    setExampleProfile('idle');
    setRecommendations({ status: 'idle' });
    setFocusSearch(true);
  }

  function retryRecommendations() {
    if (recommendations.status === 'error') {
      setRecommendations({ status: 'loading', profile: recommendations.profile });
    }
  }

  useEffect(() => {
    if (recommendations.status !== 'loading') return;
    const profile = recommendations.profile;
    const source: RecommendationSource = profile.recommendations_available ? 'saved' : 'on-demand';
    const request = ++recommendationRequest.current;
    let active = true;
    const load = async () => {
      try {
        const response = profile.recommendations_available
          ? await getRecommendationPreferences()
          : await getGeneratedCustomerRecommendations(profile.profile_ref);
        const data = validatedRecommendations(response);
        if (active && request === recommendationRequest.current) {
          setRecommendations({ status: 'ready', profile, data, source });
        }
      } catch {
        if (active && request === recommendationRequest.current) {
          setRecommendations({ status: 'error', profile });
        }
      }
    };
    void load();
    return () => { active = false; };
  }, [recommendations]);

  return <>
    {!selectedProfile && <>
      <form className="voc-profile-search" role="search" onSubmit={submitProfileSearch}>
        <label htmlFor="voc-recommendation-profile-search">Anonymous profile reference</label>
        <div><input ref={searchInput} id="voc-recommendation-profile-search" type="search" inputMode="text" maxLength={16}
          disabled={busy} autoComplete="off" spellCheck={false} pattern="[A-Fa-f0-9]{0,16}"
          aria-describedby="voc-recommendation-profile-help" placeholder="Enter a reference prefix or browse profiles"
          value={searchText} onChange={event => setSearchText(event.target.value)} />
          <button className="voc-primary" type="submit" disabled={busy}>
            {profileSearch.status === 'loading' ? 'Searching…' : searchText.trim() ? 'Find profiles' : 'Browse profiles'}
          </button>
          <button className="voc-quiet-button" type="button" disabled={busy} onClick={() => void chooseExampleProfile()}>
            {exampleProfile === 'loading' ? 'Loading example…' : 'Use saved example'}
          </button>
        </div>
        <small id="voc-recommendation-profile-help">Search by an opaque profile reference. Leave the field blank to browse 10 profiles.</small>
      </form>
      {exampleProfile === 'error' && <p className="voc-alert" role="alert">The saved example profile is unavailable. Try again.</p>}
      {profileSearch.status === 'loading' && <p className="voc-loading" role="status">Loading anonymous profiles…</p>}
      {profileSearch.status === 'error' && <p className="voc-alert" role="alert">
        {searchText.trim() && !profileSearch.query ? 'Enter up to 16 hexadecimal characters from an anonymous profile reference.'
          : 'Anonymous profiles are unavailable. Try again.'}
      </p>}
      {profileSearch.status === 'ready' && profileSearch.data.items.length === 0 &&
        <p className="voc-empty">No profiles match this reference.</p>}
      {profileSearch.status === 'ready' && profileSearch.data.items.length > 0 && <>
        <ul className="voc-recommendation-profile-list" aria-label="Anonymous customer profiles">
          {profileSearch.data.items.map(profile => <li key={profile.profile_ref}>
            <button type="button" disabled={busy}
              aria-label={`Compare recommendations for ${profileLabel(profile)}, ${number(profile.recorded_rating_events)} training ratings`}
              onClick={() => chooseProfile(profile)}>
              <strong>{profileLabel(profile)}</strong>
              <small>{number(profile.recorded_rating_events)} training ratings</small>
              {profile.recommendations_available && <small>Saved estimates</small>}
            </button>
          </li>)}
        </ul>
        {profileSearch.data.pages > 1 && <nav className="voc-pagination" aria-label="Recommendation profile pages">
          <button className="voc-quiet-button" type="button" disabled={profileSearch.page <= 1 || busy}
            onClick={() => void findProfiles(profileSearch.query, profileSearch.page - 1)}>Previous</button>
          <span>Page {profileSearch.page} of {profileSearch.data.pages}</span>
          <button className="voc-quiet-button" type="button" disabled={profileSearch.page >= profileSearch.data.pages || busy}
            onClick={() => void findProfiles(profileSearch.query, profileSearch.page + 1)}>Next</button>
        </nav>}
      </>}
    </>}
    {selectedProfile && <div className="voc-recommendation-profile-selected">
      <p><span className="voc-eyebrow">Selected profile</span><strong>{profileLabel(selectedProfile)}</strong>
        <small>{number(selectedProfile.recorded_rating_events)} training ratings</small></p>
      <button className="voc-quiet-button" type="button" onClick={clearProfile}>Choose another profile</button>
    </div>}
    {recommendations.status === 'loading' && <p className="voc-loading" role="status">
      Loading KG+GNN recommendations and Rating LSTM estimates…
    </p>}
    {recommendations.status === 'error' && <section className="voc-empty-panel" role="alert">
      <h3>Recommendations are unavailable</h3><p>Model recommendations could not be loaded for this profile. Try again.</p>
      <button className="voc-primary" type="button" onClick={retryRecommendations}>Retry recommendations</button>
    </section>}
    {recommendations.status === 'ready' && children({
      predictions: recommendations.data.predictions, source: recommendations.source,
    })}
  </>;
}
