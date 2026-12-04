cask "eureka-app" do
  arch arm: "arm64"

  version "0.5.0"
  sha256 :no_check

  url "https://github.com/phenomenon0/eureka-engine/releases/download/v#{version}/Eureka-#{arch}.dmg"
  name "Eureka"
  desc "Tiny native menu bar app and local AI engine for LLMs, Vision, Decision Models, and Creative Studio"
  homepage "https://phenomenon0.github.io/eureka-engine/"

  depends_on macos: ">= :ventura"
  depends_on arch: :arm64

  app "Eureka.app"
  binary "#{appdir}/Eureka.app/Contents/MacOS/eureka"

  zap trash: [
    "~/Library/Application Support/Eureka",
    "~/Library/Caches/Eureka",
  ]
end
