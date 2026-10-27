auth .js : have normal  api calls
api.js :  (where intercepter  logic happens  for protected  pages
    check  for  request falil  due to  access token  , then  use referh  token , if still  return error .)
    What It Does
    Every time the frontend needs data from the backend (load feed, like a video, login), it calls api.js. This file:

    Takes the endpoint (like /feed/trending)
    Adds the base URL to make the full URL (http://localhost:3000/api/feed/trending)
    Reads the JWT access token from memory
    Puts the token in the Authorization header
    Sends the request using fetch()
    If the server returns 401 (token expired), it tries to get a new token using the refresh token
    If refresh works, it retries the original request with the new token
    If refresh fails, it sends the user to the login page
    Returns the JSON response to the component that called it