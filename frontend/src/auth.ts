import { Amplify } from 'aws-amplify';
import { fetchAuthSession } from 'aws-amplify/auth';
import { cognitoUserPoolsTokenProvider } from 'aws-amplify/auth/cognito';
import { CookieStorage } from 'aws-amplify/utils';

// The user pool and app client IDs are public identifiers, not secrets: every
// visitor's browser needs them to sign in. Access is controlled by the user
// pool (invite-only) and by the backend verifying each token.
const userPoolId = import.meta.env.VITE_COGNITO_USER_POOL_ID;
const userPoolClientId = import.meta.env.VITE_COGNITO_APP_CLIENT_ID;

export const authConfigured = Boolean(userPoolId && userPoolClientId);

if (authConfigured) {
  Amplify.configure({
    Auth: {
      Cognito: {
        userPoolId,
        userPoolClientId,
        loginWith: { email: true },
      },
    },
  });

  // Keep tokens in cookies rather than localStorage (harder for injected scripts to read)
  cognitoUserPoolsTokenProvider.setKeyValueStorage(
    new CookieStorage({
      path: '/',
      sameSite: 'strict',
      secure: window.location.protocol === 'https:',
    })
  );
}

/** Authorization header for API calls; refreshes the access token when it has expired. */
export async function authHeaders(): Promise<Record<string, string>> {
  if (!authConfigured) return {};
  const { tokens } = await fetchAuthSession();
  const accessToken = tokens?.accessToken?.toString();
  return accessToken ? { Authorization: `Bearer ${accessToken}` } : {};
}
