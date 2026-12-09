import { Authenticator, ThemeProvider, type Theme } from '@aws-amplify/ui-react'
import '@aws-amplify/ui-react/styles.css'
import ChatInterface from './components/ChatInterface'
import { authConfigured } from './auth'

// Match the sign-in card to the app's dark, blue-to-purple look
const theme: Theme = {
  name: 'hooplytics',
  tokens: {
    colors: {
      brand: {
        primary: {
          10: '#1e1b4b',
          80: '#7c3aed',
          90: '#6d28d9',
          100: '#5b21b6',
        },
      },
    },
  },
}

function App() {
  // Local development without sign-in (no Cognito settings in the frontend env)
  if (!authConfigured) {
    return <ChatInterface />
  }

  return (
    <ThemeProvider theme={theme}>
      <div className="min-h-screen bg-[#0f1014] flex items-center justify-center">
        {/* Invite-only: accounts are created by an administrator, so the sign-up tab is hidden */}
        <Authenticator hideSignUp loginMechanisms={['email']}>
          {({ signOut, user }) => (
            <div className="w-full">
              <ChatInterface
                userEmail={user?.signInDetails?.loginId}
                onSignOut={signOut}
              />
            </div>
          )}
        </Authenticator>
      </div>
    </ThemeProvider>
  )
}

export default App
