import dotenv from "dotenv";
dotenv.config();

import passport from "passport";
import { Strategy as GoogleStrategy } from "passport-google-oauth20";
import { Strategy as MicrosoftStrategy } from "passport-microsoft";
import { Strategy as LinkedInStrategy } from "passport-linkedin-oauth2";

import User from "../models/User.js";

const isConfigured = (value) =>
  Boolean(value && value.trim());

/*
 * GOOGLE
 */
if (
  isConfigured(process.env.GOOGLE_CLIENT_ID) &&
  isConfigured(process.env.GOOGLE_CLIENT_SECRET)
) {
  passport.use(
    new GoogleStrategy(
      {
        clientID: process.env.GOOGLE_CLIENT_ID,
        clientSecret: process.env.GOOGLE_CLIENT_SECRET,
        callbackURL:
          process.env.GOOGLE_CALLBACK_URL ||
          "/api/auth/google/callback"
      },
      async (accessToken, refreshToken, profile, done) => {
        try {
          const email =
            profile.emails?.[0]?.value
              ?.trim()
              .toLowerCase();

          if (!email) {
            return done(
              new Error(
                "Google account did not provide an email address."
              )
            );
          }

          let user = await User.findOne({ email });

          if (!user) {
            user = await User.create({
              name:
                profile.displayName ||
                profile.name?.givenName ||
                "Google User",

              displayName:
                profile.displayName ||
                profile.name?.givenName ||
                "Google User",

              email,

              profilePic:
                profile.photos?.[0]?.value ||
                "/images/default-avatar.png",

              authProvider: "google",
              providerId: profile.id,

              role: "user",
              status: "active",
              isVerified: true
            });
          } else {
            if (user.authProvider !== "google") { return done(new Error("An account already exists with this email. Please use the existing login method or link Google from your account.")); }
            user.providerId = profile.id;
            user.isVerified = true;

            if (
              profile.photos?.[0]?.value &&
              !user.profilePic
            ) {
              user.profilePic =
                profile.photos[0].value;
            }

            await user.save();
          }

          return done(null, user);
        } catch (error) {
          return done(error);
        }
      }
    )
  );
}

/*
 * MICROSOFT
 */
if (
  isConfigured(process.env.MICROSOFT_CLIENT_ID) &&
  isConfigured(process.env.MICROSOFT_CLIENT_SECRET)
) {
  passport.use(
    new MicrosoftStrategy(
      {
        clientID: process.env.MICROSOFT_CLIENT_ID,
        clientSecret:
          process.env.MICROSOFT_CLIENT_SECRET,
        callbackURL:
          process.env.MICROSOFT_CALLBACK_URL ||
          "/api/auth/microsoft/callback"
      },
      async (accessToken, refreshToken, profile, done) => {
        try {
          const email =
            profile.emails?.[0]?.value ||
            profile._json?.mail ||
            profile._json?.userPrincipalName;

          const normalizedEmail =
            email?.trim().toLowerCase();

          if (!normalizedEmail) {
            return done(
              new Error(
                "Microsoft account did not provide an email address."
              )
            );
          }

          let user =
            await User.findOne({
              email: normalizedEmail
            });

          if (!user) {
            user = await User.create({
              name:
                profile.displayName ||
                profile.name ||
                "Microsoft User",

              displayName:
                profile.displayName ||
                profile.name ||
                "Microsoft User",

              email: normalizedEmail,

              profilePic:
                "/images/default-avatar.png",

              authProvider: "microsoft",
              providerId: profile.id,

              role: "user",
              status: "active",
              isVerified: true
            });
          } else {
            if (user.authProvider !== "microsoft") { return done(new Error("An account already exists with this email. Please use the existing login method or link Microsoft from your account.")); }
            user.providerId = profile.id;
            user.isVerified = true;

            await user.save();
          }

          return done(null, user);
        } catch (error) {
          return done(error);
        }
      }
    )
  );
}

/*
 * LINKEDIN
 */
if (
  isConfigured(process.env.LINKEDIN_CLIENT_ID) &&
  isConfigured(process.env.LINKEDIN_CLIENT_SECRET)
) {
  passport.use(
    new LinkedInStrategy(
      {
        clientID: process.env.LINKEDIN_CLIENT_ID,
        clientSecret:
          process.env.LINKEDIN_CLIENT_SECRET,
        callbackURL:
          process.env.LINKEDIN_CALLBACK_URL ||
          "/api/auth/linkedin/callback",
        scope: ["openid", "profile", "email"]
      },
      async (accessToken, refreshToken, profile, done) => {
        try {
          const email =
            profile.emails?.[0]?.value
              ?.trim()
              .toLowerCase();

          if (!email) {
            return done(
              new Error(
                "LinkedIn account did not provide an email address."
              )
            );
          }

          let user =
            await User.findOne({ email });

          if (!user) {
            user = await User.create({
              name:
                profile.displayName ||
                profile.name ||
                "LinkedIn User",

              displayName:
                profile.displayName ||
                profile.name ||
                "LinkedIn User",

              email,

              profilePic:
                profile.photos?.[0]?.value ||
                "/images/default-avatar.png",

              authProvider: "linkedin",
              providerId: profile.id,

              role: "user",
              status: "active",
              isVerified: true
            });
          } else {
            if (user.authProvider !== "linkedin") { return done(new Error("An account already exists with this email. Please use the existing login method or link LinkedIn from your account.")); }
            user.providerId = profile.id;
            user.isVerified = true;

            if (
              profile.photos?.[0]?.value &&
              !user.profilePic
            ) {
              user.profilePic =
                profile.photos[0].value;
            }

            await user.save();
          }

          return done(null, user);
        } catch (error) {
          return done(error);
        }
      }
    )
  );
}

/*
 * SESSION SERIALIZATION
 *
 * The Sargawatch application currently uses JWTs,
 * but Passport still requires these functions when
 * session support is used.
 */
passport.serializeUser((user, done) => {
  done(null, user.id);
});

passport.deserializeUser(async (id, done) => {
  try {
    const user = await User.findById(id);
    done(null, user);
  } catch (error) {
    done(error);
  }
});

export default passport;




