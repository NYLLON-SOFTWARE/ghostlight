import Combine
import Foundation
import Metal
import ModelIO
import simd

// MARK: - Persisted Imported Asset Record

struct ImportedAssetRecord: Identifiable, Codable, Equatable, Sendable {
    let id: UUID
    var name: String
    /// Relative path inside the library storage directory (`"<uuid>/<relativeModelPath>"`,
    /// or legacy flat `"<uuid>.<ext>"`).
    let fileName: String
    let fileExtension: String
    let addedAt: Date
    let triangleCount: Int

    init(
        id: UUID = UUID(),
        name: String,
        fileName: String,
        fileExtension: String,
        addedAt: Date = Date(),
        triangleCount: Int
    ) {
        self.id = id
        self.name = name
        self.fileName = fileName
        self.fileExtension = fileExtension
        self.addedAt = addedAt
        self.triangleCount = triangleCount
    }
}

// MARK: - Persistent Asset Library (Application Support/ImportedAssets/)

@MainActor
final class ImportedAssetLibrary: ObservableObject {
    @Published var records: [ImportedAssetRecord] = []

    let registry: AssetImporterRegistry
    let storageDirectory: URL
    private let manifestURL: URL

    /// Test instrumentation hook invoked inside the detached staging worker with `Thread.isMainThread`.
    var onStagingStarted: (@Sendable (Bool) -> Void)?

    nonisolated private static let maxStagedFileCount = 512
    nonisolated private static let maxStagedTotalBytes: Int64 = 512 * 1024 * 1024
    nonisolated private static let maxSiblingDiscoveryFiles = 128
    nonisolated private static let maxSiblingDiscoveryDepth = 3

    nonisolated private static let primaryModelPriority: [String] = [
        "usdz", "glb", "gltf", "usd", "usda", "usdc", "obj", "stl", "ply", "abc"
    ]

    nonisolated private static let usdCompanionExtensions: Set<String> = [
        "usd", "usda", "usdc", "usdz", "bin", "png", "jpg", "jpeg",
        "exr", "tga", "tif", "tiff", "ktx", "ktx2", "webp", "bmp"
    ]

    init(registry: AssetImporterRegistry = .shared, storageDirectory: URL? = nil) {
        self.registry = registry

        let dir: URL
        if let storageDirectory {
            dir = storageDirectory
        } else {
            let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                ?? FileManager.default.temporaryDirectory
            dir = appSupport.appendingPathComponent("ImportedAssets", isDirectory: true)
        }
        self.storageDirectory = dir
        self.manifestURL = dir.appendingPathComponent("manifest.json", isDirectory: false)

        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        loadManifest()
    }

    func fileURL(for record: ImportedAssetRecord) -> URL {
        storageDirectory.appendingPathComponent(record.fileName, isDirectory: false)
    }

    func assetFolderURL(for record: ImportedAssetRecord) -> URL? {
        guard record.fileName.contains("/"),
              let firstComponent = record.fileName.split(separator: "/").first,
              !firstComponent.isEmpty
        else {
            return nil
        }
        return storageDirectory.appendingPathComponent(String(firstComponent), isDirectory: true)
    }

    func importFile(at url: URL, device: MTLDevice) async throws -> ImportedAssetRecord {
        try await importFiles(at: [url], device: device)
    }

    /// Imports one or more user-selected URLs (a single 3D file, a folder containing a 3D model + companions,
    /// or a multi-file selection of model + `.mtl`/textures/sublayers).
    /// All file copying, directory traversal, companion discovery, and ModelIO loading run OFF `MainActor`.
    func importFiles(at urls: [URL], device: MTLDevice) async throws -> ImportedAssetRecord {
        guard !urls.isEmpty else {
            throw AssetImportError.emptyAsset
        }

        let assetID = UUID()
        let storageDir = self.storageDirectory
        let supportedExts = self.registry.supportedExtensions
        let stagingHook = self.onStagingStarted

        // Perform ALL security-scoped file staging & companion discovery off the main thread.
        let staged = try await Task.detached(priority: .userInitiated) {
            try Self.stageSelectionOffMainThread(
                urls: urls,
                assetID: assetID,
                storageDirectory: storageDir,
                supportedExtensions: supportedExts,
                onStagingStarted: stagingHook
            )
        }.value

        do {
            let result = try await registry.importAsset(
                url: staged.stagedModelURL,
                packageRootURL: staged.assetFolder,
                device: device
            )
            let record = ImportedAssetRecord(
                id: assetID,
                name: staged.displayName,
                fileName: staged.storedRelativePath,
                fileExtension: staged.fileExtension,
                addedAt: Date(),
                triangleCount: result.triangleCount
            )
            let previousRecords = records
            records.insert(record, at: 0)
            do {
                try saveManifest()
            } catch {
                // Roll back BOTH in-memory records and staged disk files if manifest persistence fails.
                records = previousRecords
                await Self.removeDirectoryOffMainThread(staged.assetFolder)
                throw error
            }
            return record
        } catch {
            await Self.removeDirectoryOffMainThread(staged.assetFolder)
            throw error
        }
    }

    func loadContent(for record: ImportedAssetRecord, device: MTLDevice) async throws -> ImportedAssetContent {
        let url = fileURL(for: record)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw AssetImportError.loadFailed("Asset file missing from library.")
        }
        let imported = try await registry.importAsset(
            url: url,
            packageRootURL: assetFolderURL(for: record),
            device: device
        )
        return ImportedAssetContent(
            record: record,
            modelRoot: imported.root,
            upAxis: imported.upAxis
        )
    }

    func delete(_ record: ImportedAssetRecord) throws {
        let previousRecords = records
        records.removeAll { $0.id == record.id }

        do {
            // Persist updated manifest FIRST so a write failure leaves both records and disk untouched.
            try saveManifest()
        } catch {
            records = previousRecords
            throw error
        }

        let targetURL = assetFolderURL(for: record) ?? fileURL(for: record)
        try? FileManager.default.removeItem(at: targetURL)
    }

    private func loadManifest() {
        guard let data = try? Data(contentsOf: manifestURL),
              let decoded = try? JSONDecoder().decode([ImportedAssetRecord].self, from: data)
        else {
            records = []
            return
        }
        // Keep only records whose stored asset files still exist on disk (supports per-asset folders & legacy flat paths)
        records = decoded.filter { FileManager.default.fileExists(atPath: fileURL(for: $0).path) }
    }

    private func saveManifest() throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(records)
        try FileManager.default.createDirectory(at: storageDirectory, withIntermediateDirectories: true)
        try data.write(to: manifestURL, options: .atomic)
    }

    // MARK: - Off-Main-Thread Staging Pipeline

    private struct StagedImportResult: Sendable {
        let assetFolder: URL
        let stagedModelURL: URL
        let storedRelativePath: String
        let displayName: String
        let fileExtension: String
    }

    private struct StagingBudget {
        var copiedFiles: Int = 0
        var copiedBytes: Int64 = 0
    }

    nonisolated private static func removeDirectoryOffMainThread(_ url: URL) async {
        await Task.detached(priority: .utility) {
            try? FileManager.default.removeItem(at: url)
        }.value
    }

    nonisolated private static func stageSelectionOffMainThread(
        urls: [URL],
        assetID: UUID,
        storageDirectory: URL,
        supportedExtensions: Set<String>,
        onStagingStarted: (@Sendable (Bool) -> Void)?
    ) throws -> StagedImportResult {
        onStagingStarted?(Thread.isMainThread)

        // Acquire security-scoped access for ALL user-selected URLs for the entire duration of staging.
        var accessedURLs: [URL] = []
        accessedURLs.reserveCapacity(urls.count)
        for url in urls {
            if url.startAccessingSecurityScopedResource() {
                accessedURLs.append(url)
            }
        }
        defer {
            for url in accessedURLs {
                url.stopAccessingSecurityScopedResource()
            }
        }

        let fm = FileManager.default
        let assetFolder = storageDirectory.appendingPathComponent(assetID.uuidString, isDirectory: true)

        do {
            try fm.createDirectory(at: storageDirectory, withIntermediateDirectories: true)
            if fm.fileExists(atPath: assetFolder.path) {
                try fm.removeItem(at: assetFolder)
            }
            try fm.createDirectory(at: assetFolder, withIntermediateDirectories: true)

            // Route by selection kind: single directory folder, multi-file selection, or single file.
            if urls.count == 1, isDirectoryURL(urls[0]) {
                return try stageFolderSelection(
                    folderURL: urls[0],
                    assetID: assetID,
                    assetFolder: assetFolder,
                    supportedExtensions: supportedExtensions
                )
            }

            if urls.count > 1 {
                return try stageMultiURLSelection(
                    urls: urls,
                    assetID: assetID,
                    assetFolder: assetFolder,
                    supportedExtensions: supportedExtensions
                )
            }

            return try stageSingleFileSelection(
                fileURL: urls[0],
                assetID: assetID,
                assetFolder: assetFolder,
                supportedExtensions: supportedExtensions
            )
        } catch {
            try? fm.removeItem(at: assetFolder)
            throw error
        }
    }

    // MARK: - Path A: Folder Import

    nonisolated private static func stageFolderSelection(
        folderURL: URL,
        assetID: UUID,
        assetFolder: URL,
        supportedExtensions: Set<String>
    ) throws -> StagedImportResult {
        let rootResolved = folderURL.standardizedFileURL.resolvingSymlinksInPath()
        let enumerated = enumerateSafeRegularFiles(
            in: rootResolved,
            maxFiles: maxStagedFileCount,
            maxDepth: 16
        )

        let modelCandidates = enumerated.filter { entry in
            supportedExtensions.contains(entry.sourceURL.pathExtension.lowercased())
        }

        guard let primary = selectPrimaryModel(from: modelCandidates) else {
            throw AssetImportError.unsupportedFormat("folder (no supported 3D model found)")
        }

        var copiedRelativePaths: Set<String> = []
        var budget = StagingBudget()

        // Copy primary model first (any read or write error on primary must fail the import).
        try copyRequiredFile(
            from: primary.sourceURL,
            relativeSubpath: primary.relativeSubpath,
            into: assetFolder,
            copiedRelativePaths: &copiedRelativePaths,
            budget: &budget
        )

        // Copy all remaining safe files in the folder preserving relative paths (e.g. ../textures/albedo.png).
        for entry in enumerated where entry.relativeSubpath != primary.relativeSubpath {
            if budget.copiedFiles >= maxStagedFileCount || budget.copiedBytes >= maxStagedTotalBytes {
                break
            }
            try copyCompanionFile(
                entry,
                into: assetFolder,
                copiedRelativePaths: &copiedRelativePaths,
                budget: &budget
            )
        }

        let stagedModelURL = assetFolder.appendingPathComponent(primary.relativeSubpath, isDirectory: false)
        let ext = primary.sourceURL.pathExtension.lowercased()
        let rawName = primary.sourceURL.deletingPathExtension().lastPathComponent
        let displayName = rawName.isEmpty ? folderURL.lastPathComponent : rawName

        return StagedImportResult(
            assetFolder: assetFolder,
            stagedModelURL: stagedModelURL,
            storedRelativePath: "\(assetID.uuidString)/\(primary.relativeSubpath)",
            displayName: displayName.isEmpty ? "Model" : displayName,
            fileExtension: ext
        )
    }

    // MARK: - Path B: Multi-File Selection Import

    nonisolated private static func stageMultiURLSelection(
        urls: [URL],
        assetID: UUID,
        assetFolder: URL,
        supportedExtensions: Set<String>
    ) throws -> StagedImportResult {
        // Expand any selected directories safely alongside individually selected files.
        var directFileURLs: [URL] = []
        var expandedFolderEntries: [(root: URL, entry: SafeResolvedCompanion)] = []

        for url in urls {
            let resolved = url.standardizedFileURL.resolvingSymlinksInPath()
            if isDirectoryURL(resolved) {
                let entries = enumerateSafeRegularFiles(in: resolved, maxFiles: maxStagedFileCount, maxDepth: 16)
                for e in entries {
                    expandedFolderEntries.append((root: resolved, entry: e))
                }
            } else if isRegularFileURL(resolved) {
                directFileURLs.append(resolved)
            }
        }

        // Explicitly selected 3D model files always take precedence over files expanded from selected companion folders.
        let directModelCandidates: [SafeResolvedCompanion] = directFileURLs
            .filter { supportedExtensions.contains($0.pathExtension.lowercased()) }
            .map { SafeResolvedCompanion(sourceURL: $0, relativeSubpath: $0.lastPathComponent) }

        let folderModelCandidates: [SafeResolvedCompanion] = expandedFolderEntries
            .filter { supportedExtensions.contains($0.entry.sourceURL.pathExtension.lowercased()) }
            .map { item in
                let folderName = item.root.lastPathComponent
                let relPath = (folderName.isEmpty || folderName == "/")
                    ? item.entry.relativeSubpath
                    : "\(folderName)/\(item.entry.relativeSubpath)"
                return SafeResolvedCompanion(sourceURL: item.entry.sourceURL, relativeSubpath: relPath)
            }

        let primaryIsFromExpandedFolder: Bool
        let primaryPicked: SafeResolvedCompanion
        if let directMatch = selectPrimaryModel(from: directModelCandidates) {
            primaryPicked = directMatch
            primaryIsFromExpandedFolder = false
        } else if let folderMatch = selectPrimaryModel(from: folderModelCandidates) {
            primaryPicked = folderMatch
            primaryIsFromExpandedFolder = true
        } else {
            let fallbackExt = urls.first?.pathExtension.lowercased() ?? ""
            throw AssetImportError.unsupportedFormat(fallbackExt.isEmpty ? "selection" : fallbackExt)
        }

        let allSourceFiles: [URL] = directFileURLs + expandedFolderEntries.map(\.entry.sourceURL)

        let primaryURL = primaryPicked.sourceURL
        let primaryExt = primaryURL.pathExtension.lowercased()
        let primaryDir = primaryURL.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath()

        var copiedRelativePaths: Set<String> = []
        var budget = StagingBudget()

        // Compute a tight common ancestor if all selected URLs belong to the same project folder tree
        // (e.g. models/ship.obj + materials/ship.mtl + textures/albedo.png, or scene.usda + layers/).
        let commonRoot = tightCommonAncestorDirectory(for: allSourceFiles, primaryModelDirectory: primaryDir)
        let stagedModelRelativePath: String

        if let commonRoot {
            let rootPath = normalizedDirectoryPath(commonRoot)
            let rootPrefix = rootPath + "/"

            func relativeUnderRoot(_ fileURL: URL) -> String? {
                let p = fileURL.standardizedFileURL.resolvingSymlinksInPath().path
                guard p.hasPrefix(rootPrefix) else { return nil }
                let rel = String(p.dropFirst(rootPrefix.count))
                return rel.isEmpty ? nil : rel
            }

            stagedModelRelativePath = relativeUnderRoot(primaryURL) ?? sanitizedFileName(primaryURL, fallbackExt: primaryExt)
            try copyRequiredFile(
                from: primaryURL,
                relativeSubpath: stagedModelRelativePath,
                into: assetFolder,
                copiedRelativePaths: &copiedRelativePaths,
                budget: &budget
            )

            for fileURL in allSourceFiles where fileURL != primaryURL {
                if budget.copiedFiles >= maxStagedFileCount || budget.copiedBytes >= maxStagedTotalBytes {
                    break
                }
                let rel = relativeUnderRoot(fileURL) ?? fileURL.lastPathComponent
                guard !rel.isEmpty, rel != stagedModelRelativePath else { continue }
                try copyCompanionFile(
                    SafeResolvedCompanion(sourceURL: fileURL, relativeSubpath: rel),
                    into: assetFolder,
                    copiedRelativePaths: &copiedRelativePaths,
                    budget: &budget
                )
            }

            // Also discover any additional readable relative companions under commonRoot.
            try stageCompanionFiles(
                forPrimarySourceURL: primaryURL,
                fileExtension: primaryExt,
                rootSourceDir: commonRoot,
                assetFolder: assetFolder,
                copiedRelativePaths: &copiedRelativePaths,
                budget: &budget
            )
        } else {
            // Files came from unrelated directories: stage direct files as siblings and preserve
            // folder-relative paths ("<folderName>/<relativeSubpath>") for expanded companion folders.
            stagedModelRelativePath = primaryIsFromExpandedFolder
                ? primaryPicked.relativeSubpath
                : sanitizedFileName(primaryURL, fallbackExt: primaryExt)
            try copyRequiredFile(
                from: primaryURL,
                relativeSubpath: stagedModelRelativePath,
                into: assetFolder,
                copiedRelativePaths: &copiedRelativePaths,
                budget: &budget
            )

            for fileURL in directFileURLs where fileURL != primaryURL {
                if budget.copiedFiles >= maxStagedFileCount || budget.copiedBytes >= maxStagedTotalBytes {
                    break
                }
                let name = fileURL.lastPathComponent
                guard !name.isEmpty, name != ".", name != "..", name != stagedModelRelativePath else { continue }
                try copyCompanionFile(
                    SafeResolvedCompanion(sourceURL: fileURL, relativeSubpath: name),
                    into: assetFolder,
                    copiedRelativePaths: &copiedRelativePaths,
                    budget: &budget
                )
            }

            for item in expandedFolderEntries where item.entry.sourceURL != primaryURL {
                if budget.copiedFiles >= maxStagedFileCount || budget.copiedBytes >= maxStagedTotalBytes {
                    break
                }
                let folderName = item.root.lastPathComponent
                let rel = (folderName.isEmpty || folderName == "/")
                    ? item.entry.relativeSubpath
                    : "\(folderName)/\(item.entry.relativeSubpath)"
                guard !rel.isEmpty, rel != stagedModelRelativePath else { continue }
                try copyCompanionFile(
                    SafeResolvedCompanion(sourceURL: item.entry.sourceURL, relativeSubpath: rel),
                    into: assetFolder,
                    copiedRelativePaths: &copiedRelativePaths,
                    budget: &budget
                )
            }

            try stageCompanionFiles(
                forPrimarySourceURL: primaryURL,
                fileExtension: primaryExt,
                rootSourceDir: primaryDir,
                assetFolder: assetFolder,
                copiedRelativePaths: &copiedRelativePaths,
                budget: &budget
            )
        }

        let stagedModelURL = assetFolder.appendingPathComponent(stagedModelRelativePath, isDirectory: false)
        let rawName = primaryURL.deletingPathExtension().lastPathComponent
        let displayName = rawName.isEmpty ? "Model" : rawName

        return StagedImportResult(
            assetFolder: assetFolder,
            stagedModelURL: stagedModelURL,
            storedRelativePath: "\(assetID.uuidString)/\(stagedModelRelativePath)",
            displayName: displayName,
            fileExtension: primaryExt
        )
    }

    // MARK: - Path C: Single File Import

    nonisolated private static func stageSingleFileSelection(
        fileURL: URL,
        assetID: UUID,
        assetFolder: URL,
        supportedExtensions: Set<String>
    ) throws -> StagedImportResult {
        let ext = fileURL.pathExtension.lowercased()
        guard supportedExtensions.contains(ext) else {
            throw AssetImportError.unsupportedFormat(ext)
        }

        let safeModelFileName = sanitizedFileName(fileURL, fallbackExt: ext)
        var copiedRelativePaths: Set<String> = []
        var budget = StagingBudget()

        try copyRequiredFile(
            from: fileURL,
            relativeSubpath: safeModelFileName,
            into: assetFolder,
            copiedRelativePaths: &copiedRelativePaths,
            budget: &budget
        )

        let rootSourceDir = fileURL.deletingLastPathComponent().standardizedFileURL
        try stageCompanionFiles(
            forPrimarySourceURL: fileURL,
            fileExtension: ext,
            rootSourceDir: rootSourceDir,
            assetFolder: assetFolder,
            copiedRelativePaths: &copiedRelativePaths,
            budget: &budget
        )

        let stagedModelURL = assetFolder.appendingPathComponent(safeModelFileName, isDirectory: false)
        let rawName = fileURL.deletingPathExtension().lastPathComponent
        let displayName = rawName.isEmpty ? "Model" : rawName

        return StagedImportResult(
            assetFolder: assetFolder,
            stagedModelURL: stagedModelURL,
            storedRelativePath: "\(assetID.uuidString)/\(safeModelFileName)",
            displayName: displayName,
            fileExtension: ext
        )
    }

    // MARK: - Companion File Discovery & Safe Relative Staging

    nonisolated private static func stageCompanionFiles(
        forPrimarySourceURL primaryURL: URL,
        fileExtension ext: String,
        rootSourceDir: URL,
        assetFolder: URL,
        copiedRelativePaths: inout Set<String>,
        budget: inout StagingBudget
    ) throws {
        switch ext {
        case "obj":
            try stageOBJCompanions(
                objURL: primaryURL,
                rootSourceDir: rootSourceDir,
                assetFolder: assetFolder,
                copiedRelativePaths: &copiedRelativePaths,
                budget: &budget
            )
        case "usd", "usda", "usdc":
            try stageUSDCompanions(
                rootUSDURL: primaryURL,
                rootSourceDir: rootSourceDir,
                assetFolder: assetFolder,
                copiedRelativePaths: &copiedRelativePaths,
                budget: &budget
            )
        case "gltf":
            try stageGLTFCompanions(
                gltfURL: primaryURL,
                rootSourceDir: rootSourceDir,
                assetFolder: assetFolder,
                copiedRelativePaths: &copiedRelativePaths,
                budget: &budget
            )
        default:
            break
        }
    }

    nonisolated private static func stageGLTFCompanions(
        gltfURL: URL,
        rootSourceDir: URL,
        assetFolder: URL,
        copiedRelativePaths: inout Set<String>,
        budget: inout StagingBudget
    ) throws {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: gltfURL.path),
              let fileSize = attrs[.size] as? NSNumber,
              fileSize.intValue <= 64 * 1024 * 1024,
              let data = try? Data(contentsOf: gltfURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return
        }

        let gltfDir = gltfURL.deletingLastPathComponent().standardizedFileURL
        var uriRefs: [String] = []

        if let buffers = json["buffers"] as? [[String: Any]] {
            for buf in buffers {
                if let uri = buf["uri"] as? String {
                    uriRefs.append(uri)
                }
            }
        }
        if let images = json["images"] as? [[String: Any]] {
            for img in images {
                if let uri = img["uri"] as? String {
                    uriRefs.append(uri)
                }
            }
        }

        let fm = FileManager.default
        let assetFolderResolved = assetFolder.standardizedFileURL.resolvingSymlinksInPath()
        let assetFolderPrefix = normalizedDirectoryPath(assetFolderResolved) + "/"
        let rootResolved = rootSourceDir.standardizedFileURL.resolvingSymlinksInPath()
        let rootPrefix = normalizedDirectoryPath(rootResolved) + "/"
        let gltfResolved = gltfURL.standardizedFileURL.resolvingSymlinksInPath()
        let gltfRelDir: String
        if gltfResolved.path.hasPrefix(rootPrefix) {
            let relPath = String(gltfResolved.path.dropFirst(rootPrefix.count))
            gltfRelDir = (relPath as NSString).deletingLastPathComponent
        } else {
            gltfRelDir = ""
        }

        for rawURI in uriRefs {
            let trimmed = rawURI.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty || trimmed.lowercased().hasPrefix("data:") {
                continue
            }
            let lower = trimmed.lowercased()
            if lower.hasPrefix("http://") || lower.hasPrefix("https://") || trimmed.hasPrefix("/") {
                continue
            }
            let decoded = (trimmed.removingPercentEncoding ?? trimmed).replacingOccurrences(of: "\\", with: "/")
            let expectedRel = gltfRelDir.isEmpty ? decoded : "\(gltfRelDir)/\(decoded)"
            let stagedAtExpected = assetFolderResolved.appendingPathComponent(expectedRel, isDirectory: false)
                .standardizedFileURL.resolvingSymlinksInPath()
            let stagedFlat = assetFolderResolved.appendingPathComponent(decoded, isDirectory: false)
                .standardizedFileURL.resolvingSymlinksInPath()
            let hasStagedExpected = stagedAtExpected.path.hasPrefix(assetFolderPrefix)
                && fm.fileExists(atPath: stagedAtExpected.path)
            let hasStagedFlat = stagedFlat.path.hasPrefix(assetFolderPrefix)
                && fm.fileExists(atPath: stagedFlat.path)
            if copiedRelativePaths.contains(expectedRel)
                || copiedRelativePaths.contains(decoded)
                || hasStagedExpected
                || hasStagedFlat
            {
                continue
            }

            if let resolved = resolveSafeRelativeReference(decoded, relativeTo: gltfDir, rootSourceDir: rootSourceDir),
               fm.isReadableFile(atPath: resolved.sourceURL.path)
            {
                try copyCompanionFile(resolved, into: assetFolder, copiedRelativePaths: &copiedRelativePaths, budget: &budget)
            } else {
                // Only throw the helpful folder/GLB prompt when the candidate stays inside rootSourceDir (not a traversal escape).
                let candidate = gltfDir.appendingPathComponent(decoded).standardizedFileURL.resolvingSymlinksInPath()
                if candidate.path.hasPrefix(rootPrefix) {
                    throw AssetImportError.loadFailed(
                        "Cannot access external glTF resource '\(trimmed)'. Select the folder containing the .gltf and its .bin/textures, or use a self-contained .glb file."
                    )
                }
            }
        }
    }

    nonisolated private static func stageOBJCompanions(
        objURL: URL,
        rootSourceDir: URL,
        assetFolder: URL,
        copiedRelativePaths: inout Set<String>,
        budget: inout StagingBudget
    ) throws {
        let objDir = objURL.deletingLastPathComponent().standardizedFileURL
        var mtlRefs: [String] = []

        if let objText = readTextFile(at: objURL) {
            for rawLine in objText.components(separatedBy: .newlines) {
                let line = stripHashComment(rawLine).trimmingCharacters(in: .whitespacesAndNewlines)
                guard !line.isEmpty else { continue }
                let lower = line.lowercased()
                if lower.hasPrefix("mtllib ") || lower.hasPrefix("mtllib\t") {
                    let remainder = String(line.dropFirst(6)).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !remainder.isEmpty {
                        if resolveSafeRelativeReference(remainder, relativeTo: objDir, rootSourceDir: rootSourceDir) != nil {
                            mtlRefs.append(remainder)
                        } else {
                            let tokens = remainder.split(whereSeparator: { $0 == " " || $0 == "\t" }).map(String.init)
                            mtlRefs.append(contentsOf: tokens)
                        }
                    }
                }
            }
        }

        let sameStemMTL = objURL.deletingPathExtension().lastPathComponent + ".mtl"
        mtlRefs.append(sameStemMTL)

        var visitedMTLs: Set<URL> = []
        for ref in mtlRefs {
            guard let resolved = resolveSafeRelativeReference(ref, relativeTo: objDir, rootSourceDir: rootSourceDir) else {
                continue
            }
            guard !visitedMTLs.contains(resolved.sourceURL) else { continue }
            visitedMTLs.insert(resolved.sourceURL)

            try copyCompanionFile(resolved, into: assetFolder, copiedRelativePaths: &copiedRelativePaths, budget: &budget)
            try stageMTLTextureCompanions(
                mtlURL: resolved.sourceURL,
                rootSourceDir: rootSourceDir,
                assetFolder: assetFolder,
                copiedRelativePaths: &copiedRelativePaths,
                budget: &budget
            )
        }
    }

    nonisolated private static func stageMTLTextureCompanions(
        mtlURL: URL,
        rootSourceDir: URL,
        assetFolder: URL,
        copiedRelativePaths: inout Set<String>,
        budget: inout StagingBudget
    ) throws {
        guard let mtlText = readTextFile(at: mtlURL) else { return }
        let mtlDir = mtlURL.deletingLastPathComponent().standardizedFileURL

        let textureDirectives: Set<String> = [
            "bump", "disp", "decal", "norm", "refl", "map_bump", "map_ka", "map_kd",
            "map_ks", "map_ns", "map_d", "map_ke", "map_pr", "map_pm", "map_ps",
            "map_ao", "map_rma", "map_orm", "map_roughness", "map_metallic", "map_normal"
        ]

        for rawLine in mtlText.components(separatedBy: .newlines) {
            let line = stripHashComment(rawLine).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !line.isEmpty else { continue }

            guard let firstSpace = line.firstIndex(where: { $0 == " " || $0 == "\t" }) else { continue }
            let directive = String(line[..<firstSpace]).lowercased()
            guard directive.hasPrefix("map_") || textureDirectives.contains(directive) else { continue }

            let remainder = String(line[firstSpace...]).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !remainder.isEmpty else { continue }

            let candidatePath = extractMTLTexturePath(from: remainder, relativeTo: mtlDir, rootSourceDir: rootSourceDir)
            if let candidatePath,
               let resolved = resolveSafeRelativeReference(candidatePath, relativeTo: mtlDir, rootSourceDir: rootSourceDir) {
                try copyCompanionFile(resolved, into: assetFolder, copiedRelativePaths: &copiedRelativePaths, budget: &budget)
            }
        }
    }

    nonisolated private static func extractMTLTexturePath(
        from remainder: String,
        relativeTo mtlDir: URL,
        rootSourceDir: URL
    ) -> String? {
        if !remainder.hasPrefix("-"),
           resolveSafeRelativeReference(remainder, relativeTo: mtlDir, rootSourceDir: rootSourceDir) != nil {
            return remainder
        }

        let tokens = remainder.split(whereSeparator: { $0 == " " || $0 == "\t" }).map(String.init)
        var i = 0
        while i < tokens.count {
            let tok = tokens[i]
            if tok.hasPrefix("-") {
                switch tok.lowercased() {
                case "-blendu", "-blendv", "-cc", "-clamp", "-bm", "-boost", "-imfchan", "-texres", "-type":
                    i += 2
                case "-mm":
                    i += 3
                case "-o", "-s", "-t":
                    i += 1
                    var consumed = 0
                    while i < tokens.count && consumed < 3 && Double(tokens[i]) != nil {
                        i += 1
                        consumed += 1
                    }
                default:
                    i += 1
                }
            } else {
                let joined = tokens[i...].joined(separator: " ")
                if resolveSafeRelativeReference(joined, relativeTo: mtlDir, rootSourceDir: rootSourceDir) != nil {
                    return joined
                }
                return tok
            }
        }
        return tokens.last
    }

    nonisolated private static func stageUSDCompanions(
        rootUSDURL: URL,
        rootSourceDir: URL,
        assetFolder: URL,
        copiedRelativePaths: inout Set<String>,
        budget: inout StagingBudget
    ) throws {
        var queue: [URL] = [rootUSDURL.standardizedFileURL]
        var visited: Set<URL> = [rootUSDURL.standardizedFileURL.resolvingSymlinksInPath()]
        let usdSubExtensions: Set<String> = ["usd", "usda", "usdc"]
        var sawBinaryCrate = false

        while !queue.isEmpty {
            let currentURL = queue.removeFirst()
            let currentDir = currentURL.deletingLastPathComponent().standardizedFileURL
            let (refs, isBinaryCrate) = extractUSDAssetReferences(from: currentURL)
            if isBinaryCrate {
                sawBinaryCrate = true
            }

            // 1. Copy references discovered from @...@ syntax / ASCII table
            for ref in refs {
                guard let resolved = resolveSafeRelativeReference(ref, relativeTo: currentDir, rootSourceDir: rootSourceDir) else {
                    continue
                }
                try copyCompanionFile(resolved, into: assetFolder, copiedRelativePaths: &copiedRelativePaths, budget: &budget)

                let ext = resolved.sourceURL.pathExtension.lowercased()
                if usdSubExtensions.contains(ext) && !visited.contains(resolved.sourceURL) {
                    visited.insert(resolved.sourceURL)
                    queue.append(resolved.sourceURL)
                }
            }

            // 2. Inspect ModelIO material properties (handles compressed Pixar binary .usdc crate string tables!)
            if isBinaryCrate || currentURL.pathExtension.lowercased() == "usdc" || currentURL.pathExtension.lowercased() == "usd" {
                let mdlRefs = extractModelIOCompanionURLs(from: currentURL, rootSourceDir: rootSourceDir)
                for resolved in mdlRefs {
                    try copyCompanionFile(resolved, into: assetFolder, copiedRelativePaths: &copiedRelativePaths, budget: &budget)
                }
            }
        }

        // 3. For binary .usdc/.usd crates (where sublayers/textures live in compressed LZ4 tables),
        // also copy accessible sibling USD & texture companions inside rootSourceDir within strict bounds.
        let primaryExt = rootUSDURL.pathExtension.lowercased()
        if sawBinaryCrate || primaryExt == "usdc" || primaryExt == "usd" {
            let rootResolved = rootSourceDir.standardizedFileURL.resolvingSymlinksInPath()
            let candidates = enumerateSafeRegularFiles(
                in: rootResolved,
                maxFiles: maxSiblingDiscoveryFiles,
                maxDepth: maxSiblingDiscoveryDepth
            )
            let primaryResolved = rootUSDURL.standardizedFileURL.resolvingSymlinksInPath()
            for candidate in candidates {
                guard candidate.sourceURL != primaryResolved else { continue }
                let ext = candidate.sourceURL.pathExtension.lowercased()
                guard usdCompanionExtensions.contains(ext) else { continue }
                if budget.copiedFiles >= maxStagedFileCount || budget.copiedBytes >= maxStagedTotalBytes {
                    break
                }
                try copyCompanionFile(candidate, into: assetFolder, copiedRelativePaths: &copiedRelativePaths, budget: &budget)
            }
        }
    }

    nonisolated private static func extractModelIOCompanionURLs(
        from usdURL: URL,
        rootSourceDir: URL
    ) -> [SafeResolvedCompanion] {
        let asset = MDLAsset(url: usdURL)
        guard asset.count > 0 else { return [] }

        let rootResolved = rootSourceDir.standardizedFileURL.resolvingSymlinksInPath()
        let rootPath = normalizedDirectoryPath(rootResolved)
        let rootPrefix = rootPath + "/"
        let currentDir = usdURL.deletingLastPathComponent().standardizedFileURL

        var results: [SafeResolvedCompanion] = []
        var seen: Set<String> = []

        func considerURL(_ candidateURL: URL) {
            let resolved: URL
            if candidateURL.isFileURL {
                resolved = candidateURL.standardizedFileURL.resolvingSymlinksInPath()
            } else {
                let relStr = candidateURL.relativeString
                if let safe = resolveSafeRelativeReference(relStr, relativeTo: currentDir, rootSourceDir: rootSourceDir) {
                    if !seen.contains(safe.relativeSubpath) {
                        seen.insert(safe.relativeSubpath)
                        results.append(safe)
                    }
                }
                return
            }

            let path = resolved.path
            guard path.hasPrefix(rootPrefix), isRegularFileURL(resolved) else { return }
            let rel = String(path.dropFirst(rootPrefix.count))
            guard !rel.isEmpty, !seen.contains(rel) else { return }
            seen.insert(rel)
            results.append(SafeResolvedCompanion(sourceURL: resolved, relativeSubpath: rel))
        }

        func walk(_ obj: MDLObject) {
            if let mesh = obj as? MDLMesh, let submeshes = mesh.submeshes as? [MDLSubmesh] {
                for sub in submeshes {
                    guard let material = sub.material else { continue }
                    for idx in 0..<material.count {
                        guard let prop = material[idx] else { continue }
                        if prop.type == .URL, let urlVal = prop.urlValue {
                            considerURL(urlVal)
                        } else if prop.type == .string, let strVal = prop.stringValue,
                                  let safe = resolveSafeRelativeReference(strVal, relativeTo: currentDir, rootSourceDir: rootSourceDir)
                        {
                            if !seen.contains(safe.relativeSubpath) {
                                seen.insert(safe.relativeSubpath)
                                results.append(safe)
                            }
                        } else if prop.type == .texture,
                                  let urlTex = prop.textureSamplerValue?.texture as? MDLURLTexture
                        {
                            considerURL(urlTex.url)
                        }
                    }
                }
            }
            for child in obj.children.objects {
                walk(child)
            }
        }

        for i in 0..<asset.count {
            walk(asset.object(at: i))
        }
        return results
    }

    nonisolated private static func extractUSDAssetReferences(from url: URL) -> (refs: [String], isBinaryCrate: Bool) {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let fileSize = attrs[.size] as? NSNumber,
              fileSize.intValue <= 64 * 1024 * 1024,
              let data = try? Data(contentsOf: url)
        else {
            return ([], false)
        }

        var refs: [String] = []
        var seen: Set<String> = []

        func addCandidate(_ raw: String) {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, trimmed.count <= 512, !seen.contains(trimmed) else { return }
            seen.insert(trimmed)
            refs.append(trimmed)
        }

        let bytes = [UInt8](data)
        let isBinaryCrate = bytes.count >= 8 && String(bytes: bytes[0..<8], encoding: .ascii) == "PXR-USDC"

        if !isBinaryCrate {
            var i = 0
            while i < bytes.count {
                if bytes[i] == 0x40 { // '@'
                    let isTriple = (i + 2 < bytes.count && bytes[i + 1] == 0x40 && bytes[i + 2] == 0x40)
                    let start = i + (isTriple ? 3 : 1)
                    var end = start
                    var valid = true
                    while end < bytes.count && (end - start) <= 512 {
                        let b = bytes[end]
                        if b == 0x0A || b == 0x0D || b == 0x00 {
                            valid = false
                            break
                        }
                        if isTriple {
                            if b == 0x40 && end + 2 < bytes.count && bytes[end + 1] == 0x40 && bytes[end + 2] == 0x40 {
                                break
                            }
                        } else if b == 0x40 {
                            break
                        }
                        end += 1
                    }
                    if valid && end < bytes.count && end > start {
                        if let str = String(bytes: bytes[start..<end], encoding: .utf8) {
                            addCandidate(str)
                        }
                        i = end + (isTriple ? 3 : 1)
                        continue
                    }
                }
                i += 1
            }
        } else {
            var start = -1
            for idx in 0...bytes.count {
                let isPrintable = idx < bytes.count && bytes[idx] >= 0x20 && bytes[idx] <= 0x7E
                if isPrintable {
                    if start < 0 { start = idx }
                } else if start >= 0 {
                    let len = idx - start
                    if len >= 4 && len <= 512,
                       let token = String(bytes: bytes[start..<idx], encoding: .ascii),
                       let dotIdx = token.lastIndex(of: ".") {
                        let ext = String(token[token.index(after: dotIdx)...]).lowercased()
                        if usdCompanionExtensions.contains(ext) {
                            addCandidate(token)
                        }
                    }
                    start = -1
                }
            }
        }

        return (refs, isBinaryCrate)
    }

    // MARK: - Safe File System & Containment Utilities

    private struct SafeResolvedCompanion {
        let sourceURL: URL
        let relativeSubpath: String
    }

    nonisolated private static func isDirectoryURL(_ url: URL) -> Bool {
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue
    }

    nonisolated private static func isRegularFileURL(_ url: URL) -> Bool {
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) && !isDir.boolValue
    }

    nonisolated private static func normalizedDirectoryPath(_ dirURL: URL) -> String {
        let p = dirURL.standardizedFileURL.resolvingSymlinksInPath().path
        return (p.count > 1 && p.hasSuffix("/")) ? String(p.dropLast()) : p
    }

    nonisolated private static func sanitizedFileName(_ url: URL, fallbackExt: String) -> String {
        let raw = url.lastPathComponent
        if raw.isEmpty || raw == "." || raw == ".." || raw.contains("/") {
            return fallbackExt.isEmpty ? "model" : "model.\(fallbackExt)"
        }
        return raw
    }

    nonisolated private static func selectPrimaryModel(from candidates: [SafeResolvedCompanion]) -> SafeResolvedCompanion? {
        candidates.min { lhs, rhs in
            let lhsDepth = lhs.relativeSubpath.split(separator: "/").count
            let rhsDepth = rhs.relativeSubpath.split(separator: "/").count
            if lhsDepth != rhsDepth {
                return lhsDepth < rhsDepth
            }
            let lhsExt = lhs.sourceURL.pathExtension.lowercased()
            let rhsExt = rhs.sourceURL.pathExtension.lowercased()
            let lhsRank = primaryModelPriority.firstIndex(of: lhsExt) ?? Int.max
            let rhsRank = primaryModelPriority.firstIndex(of: rhsExt) ?? Int.max
            if lhsRank != rhsRank {
                return lhsRank < rhsRank
            }
            return lhs.relativeSubpath.localizedStandardCompare(rhs.relativeSubpath) == .orderedAscending
        }
    }

    /// Computes a tight common ancestor directory if all files live within at most 3 levels above `primaryModelDirectory`.
    nonisolated private static func tightCommonAncestorDirectory(
        for fileURLs: [URL],
        primaryModelDirectory: URL
    ) -> URL? {
        guard !fileURLs.isEmpty else { return nil }
        let dirComponentsList = fileURLs.map {
            $0.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath().pathComponents
        }
        guard var common = dirComponentsList.first else { return nil }
        for comps in dirComponentsList.dropFirst() {
            var matchLen = 0
            let limit = min(common.count, comps.count)
            while matchLen < limit && common[matchLen] == comps[matchLen] {
                matchLen += 1
            }
            common = Array(common.prefix(matchLen))
        }
        // Reject filesystem root or overly broad system prefixes
        guard common.count >= 2 else { return nil }
        let primaryComps = primaryModelDirectory.standardizedFileURL.resolvingSymlinksInPath().pathComponents
        guard primaryComps.count >= common.count, (primaryComps.count - common.count) <= 3 else {
            return nil
        }
        var url = URL(fileURLWithPath: common[0], isDirectory: true)
        for comp in common.dropFirst() {
            url.appendPathComponent(comp, isDirectory: true)
        }
        return url.standardizedFileURL
    }

    nonisolated private static func enumerateSafeRegularFiles(
        in rootDir: URL,
        maxFiles: Int,
        maxDepth: Int
    ) -> [SafeResolvedCompanion] {
        let fm = FileManager.default
        let rootResolved = rootDir.standardizedFileURL.resolvingSymlinksInPath()
        let rootPath = normalizedDirectoryPath(rootResolved)
        let rootPrefix = rootPath + "/"

        var results: [SafeResolvedCompanion] = []
        var visitedDirs: Set<String> = [rootPath]
        var queue: [(dir: URL, depth: Int)] = [(rootResolved, 0)]

        while !queue.isEmpty && results.count < maxFiles {
            let (currentDir, depth) = queue.removeFirst()
            guard let items = try? fm.contentsOfDirectory(
                at: currentDir,
                includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey, .isRegularFileKey],
                options: [.skipsHiddenFiles]
            ) else {
                continue
            }

            let sortedItems = items.sorted { $0.lastPathComponent < $1.lastPathComponent }
            for item in sortedItems {
                if results.count >= maxFiles { break }

                let resolvedItem = item.standardizedFileURL.resolvingSymlinksInPath()
                let resolvedPath = resolvedItem.path
                // Strictly reject symlinks or entries escaping outside rootDir
                guard resolvedPath.hasPrefix(rootPrefix) else { continue }

                var isDir: ObjCBool = false
                guard fm.fileExists(atPath: resolvedPath, isDirectory: &isDir) else { continue }

                if isDir.boolValue {
                    if depth < maxDepth && !visitedDirs.contains(resolvedPath) {
                        visitedDirs.insert(resolvedPath)
                        queue.append((resolvedItem, depth + 1))
                    }
                } else {
                    let rel = String(resolvedPath.dropFirst(rootPrefix.count))
                    if !rel.isEmpty {
                        results.append(SafeResolvedCompanion(sourceURL: resolvedItem, relativeSubpath: rel))
                    }
                }
            }
        }

        return results
    }

    /// Resolves a referenced companion path relative to `currentDir` while strictly enforcing
    /// that the symlink-resolved target remains inside `rootSourceDir` (rejecting absolute paths,
    /// URI schemes, and `..` / symlink escapes above `rootSourceDir`).
    nonisolated private static func resolveSafeRelativeReference(
        _ rawRef: String,
        relativeTo currentDir: URL,
        rootSourceDir: URL
    ) -> SafeResolvedCompanion? {
        var cleaned = rawRef.trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "\"'")))
        guard !cleaned.isEmpty else { return nil }

        let lower = cleaned.lowercased()
        if lower.hasPrefix("http://") || lower.hasPrefix("https://") || lower.hasPrefix("file://")
            || cleaned.hasPrefix("/") || cleaned.hasPrefix("~") || cleaned.hasPrefix("\\")
        {
            return nil
        }
        if cleaned.count >= 2 && cleaned[cleaned.index(after: cleaned.startIndex)] == ":" {
            return nil
        }

        cleaned = cleaned.replacingOccurrences(of: "\\", with: "/")

        let rootPath = normalizedDirectoryPath(rootSourceDir)
        let rootPrefix = rootPath + "/"

        let candidate = currentDir.appendingPathComponent(cleaned).standardizedFileURL
        let candidateResolved = candidate.resolvingSymlinksInPath()
        let candidatePath = candidateResolved.path

        guard candidatePath.hasPrefix(rootPrefix) else {
            return nil
        }

        guard isRegularFileURL(candidateResolved) else {
            return nil
        }

        let relativeSubpath = String(candidatePath.dropFirst(rootPrefix.count))
        guard !relativeSubpath.isEmpty else { return nil }
        return SafeResolvedCompanion(sourceURL: candidateResolved, relativeSubpath: relativeSubpath)
    }

    /// Copies the required primary model file into `assetFolder` — any read or write error throws.
    nonisolated private static func copyRequiredFile(
        from sourceURL: URL,
        relativeSubpath: String,
        into assetFolder: URL,
        copiedRelativePaths: inout Set<String>,
        budget: inout StagingBudget
    ) throws {
        guard !copiedRelativePaths.contains(relativeSubpath) else { return }

        let destinationURL = assetFolder.appendingPathComponent(relativeSubpath, isDirectory: false)
        let destParent = destinationURL.deletingLastPathComponent()
        let fm = FileManager.default

        try fm.createDirectory(at: destParent, withIntermediateDirectories: true)
        if fm.fileExists(atPath: destinationURL.path) {
            try fm.removeItem(at: destinationURL)
        }

        let bytesCopied = try streamCopyFile(from: sourceURL, to: destinationURL)
        copiedRelativePaths.insert(relativeSubpath)
        budget.copiedFiles += 1
        budget.copiedBytes += bytesCopied
    }

    /// Copies a companion file into `assetFolder`, skipping cleanly if the SOURCE file is missing or
    /// blocked by OS sandbox read permissions, while ALWAYS rethrowing DESTINATION write failures.
    nonisolated private static func copyCompanionFile(
        _ companion: SafeResolvedCompanion,
        into assetFolder: URL,
        copiedRelativePaths: inout Set<String>,
        budget: inout StagingBudget
    ) throws {
        guard !copiedRelativePaths.contains(companion.relativeSubpath) else { return }
        guard budget.copiedFiles < maxStagedFileCount && budget.copiedBytes < maxStagedTotalBytes else { return }

        let fm = FileManager.default
        guard fm.isReadableFile(atPath: companion.sourceURL.path) else {
            return
        }

        // Open source handle FIRST so unreadable/sandboxed companion sources skip cleanly before touching destination.
        let readHandle: FileHandle
        do {
            readHandle = try FileHandle(forReadingFrom: companion.sourceURL)
        } catch {
            // Unreadable/missing source companion: skip cleanly without aborting primary import.
            return
        }
        defer { try? readHandle.close() }

        let destinationURL = assetFolder.appendingPathComponent(companion.relativeSubpath, isDirectory: false)
        let destParent = destinationURL.deletingLastPathComponent()

        // Any failure creating destination directories or writing destination bytes MUST propagate & roll back.
        try fm.createDirectory(at: destParent, withIntermediateDirectories: true)
        if fm.fileExists(atPath: destinationURL.path) {
            try fm.removeItem(at: destinationURL)
        }

        let created = fm.createFile(atPath: destinationURL.path, contents: nil)
        guard created else {
            throw AssetImportError.loadFailed("Could not create staged destination file '\(companion.relativeSubpath)'.")
        }

        let writeHandle = try FileHandle(forWritingTo: destinationURL)
        defer { try? writeHandle.close() }

        var bytesCopied: Int64 = 0
        let chunkSize = 256 * 1024
        while true {
            let chunk: Data?
            do {
                chunk = try readHandle.read(upToCount: chunkSize)
            } catch {
                // Source read error mid-file: clean partial companion and skip gracefully.
                try? fm.removeItem(at: destinationURL)
                return
            }
            guard let data = chunk, !data.isEmpty else { break }
            try writeHandle.write(contentsOf: data)
            bytesCopied += Int64(data.count)
            if budget.copiedBytes + bytesCopied > maxStagedTotalBytes {
                try? fm.removeItem(at: destinationURL)
                return
            }
        }

        copiedRelativePaths.insert(companion.relativeSubpath)
        budget.copiedFiles += 1
        budget.copiedBytes += bytesCopied
    }

    nonisolated private static func streamCopyFile(from sourceURL: URL, to destinationURL: URL) throws -> Int64 {
        let readHandle = try FileHandle(forReadingFrom: sourceURL)
        defer { try? readHandle.close() }

        let fm = FileManager.default
        let created = fm.createFile(atPath: destinationURL.path, contents: nil)
        guard created else {
            throw AssetImportError.loadFailed("Could not create destination file at \(destinationURL.lastPathComponent).")
        }

        let writeHandle = try FileHandle(forWritingTo: destinationURL)
        defer { try? writeHandle.close() }

        var totalBytes: Int64 = 0
        let chunkSize = 256 * 1024
        while let data = try readHandle.read(upToCount: chunkSize), !data.isEmpty {
            try writeHandle.write(contentsOf: data)
            totalBytes += Int64(data.count)
        }
        return totalBytes
    }

    nonisolated private static func readTextFile(at url: URL) -> String? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return String(data: data, encoding: .utf8) ?? String(data: data, encoding: .isoLatin1)
    }

    nonisolated private static func stripHashComment(_ line: String) -> String {
        if let hashIdx = line.firstIndex(of: "#") {
            return String(line[..<hashIdx])
        }
        return line
    }
}

// MARK: - Normalized Imported Asset StageContent

@MainActor
final class ImportedAssetContent: StageContent {
    let record: ImportedAssetRecord
    let upAxis: AssetUpAxis

    var id: String { "asset-\(record.id.uuidString)" }
    var title: String { record.name }

    /// Root hierarchy: `rootNode` (pivot) -> `scaleNode` -> `tiltNode` -> `spinnerNode` -> `normalizedModelNode`
    let rootNode: StageNode
    private let scaleNode: StageNode
    private let tiltNode: StageNode
    private let spinnerNode: StageNode
    private let normalizedModelNode: StageNode
    private let motesNode: StageNode

    private let rawBoundsMin: SIMD3<Float>
    private let rawBoundsMax: SIMD3<Float>
    private var lastGeometry: FoldedStageGeometry?
    private var normalizedHeight: Float = 0.040
    private var normalizedRadius: Float = 0.022

    var yawAngle: Float = 0.0
    var pitchAngle: Float = 0.0
    /// Defaults to `false` because `AppState` centrally drives smooth continuous 120 Hz turntable rotation across all modes.
    var autoSpinEnabled: Bool = false
    private var isDragging: Bool = false

    /// User pinch scale multiplier clamped to `[0.4, 2.0]`.
    var userScale: Float = 1.0 {
        didSet {
            userScale = min(max(userScale, 0.4), 2.0)
        }
    }

    var glowCenterStageXZ: SIMD2<Float> {
        let pivot = lastGeometry?.stagePivot ?? SIMD3<Float>(0, 0, 0.033)
        return SIMD2<Float>(pivot.x, pivot.z)
    }

    var glowRadiusMeters: Float {
        max(0.020, normalizedRadius * 1.45 * userScale)
    }

    var accentColor: SIMD3<Float> {
        SIMD3<Float>(0.24, 0.88, 1.0)
    }

    init(record: ImportedAssetRecord, modelRoot: StageNode, upAxis: AssetUpAxis) {
        self.record = record
        self.upAxis = upAxis

        if let bounds = modelRoot.worldBounds() {
            self.rawBoundsMin = bounds.min
            self.rawBoundsMax = bounds.max
        } else {
            self.rawBoundsMin = SIMD3<Float>(-0.5, -0.5, -0.5)
            self.rawBoundsMax = SIMD3<Float>(0.5, 0.5, 0.5)
        }

        self.normalizedModelNode = StageNode(
            name: "NormalizedModel_\(record.name)",
            children: [modelRoot],
            castsShadow: false,
            receivesReflection: false
        )
        self.spinnerNode = StageNode(
            name: "AssetSpinner",
            children: [normalizedModelNode],
            castsShadow: false,
            receivesReflection: false
        )
        self.tiltNode = StageNode(
            name: "AssetTilt",
            children: [spinnerNode],
            castsShadow: false,
            receivesReflection: false
        )
        self.scaleNode = StageNode(
            name: "AssetScale",
            children: [tiltNode],
            castsShadow: false,
            receivesReflection: false
        )
        self.motesNode = StageNode(
            name: "AssetDepthMotes",
            castsShadow: false,
            receivesReflection: false,
            passTag: .mote
        )
        self.rootNode = StageNode(
            name: "ImportedAssetPivot_\(record.name)",
            children: [scaleNode, motesNode],
            castsShadow: false,
            receivesReflection: false
        )
    }

    func applyUserScaleMultiplier(_ factor: Float) {
        guard factor.isFinite && factor > 0 else { return }
        userScale = min(max(userScale * factor, 0.4), 2.0)
    }

    func resetTransform() {
        yawAngle = 0.0
        pitchAngle = 0.0
        userScale = 1.0
    }

    func rebuildGeometryIfNeeded(device: MTLDevice, geometry: FoldedStageGeometry) {
        if motesNode.mesh == nil {
            motesNode.mesh = ProceduralPrimitives.makeMotes(device: device, count: 64, seed: 777)
        }

        guard lastGeometry != geometry else { return }
        lastGeometry = geometry

        let stageEnv = SafeStageEnvelope.sculpture(for: geometry)
        let halfSize = stageEnv.size * 0.5

        // Normalize into a local origin-centered envelope (min.y = 0, center XZ = (0, 0))
        // so scaleNode and spinnerNode operate cleanly around the sculpture's base center without floor clipping.
        let localEnv = SafeStageEnvelope(
            minBounds: SIMD3<Float>(-halfSize.x, 0.0, -halfSize.z),
            maxBounds: SIMD3<Float>(halfSize.x, stageEnv.size.y, halfSize.z)
        )

        let normTransform = StageNormalizer.computeNormalizationTransform(
            boundsMin: rawBoundsMin,
            boundsMax: rawBoundsMax,
            upAxis: upAxis,
            envelope: localEnv
        )
        normalizedModelNode.localTransform = normTransform

        if let normBounds = normalizedModelNode.worldBounds() {
            let size = normBounds.max - normBounds.min
            normalizedHeight = max(size.y, 0.01)
            normalizedRadius = max(hypot(size.x, size.z) * 0.5, 0.012)
        } else {
            normalizedHeight = stageEnv.size.y
            normalizedRadius = min(halfSize.x, halfSize.z)
        }

        // Place stage pivot on the floor at envelope XZ center; keep motes anchored in stage coordinates
        let pivotXZ = SIMD3<Float>(stageEnv.center.x, 0.0, stageEnv.center.z)
        rootNode.localTransform = Self.translationMatrix(pivotXZ)
        motesNode.localTransform = Self.translationMatrix(-pivotXZ)
    }

    func update(
        time: Float,
        dt: Float,
        geometry: FoldedStageGeometry,
        calibration: CalibrationSettings,
        look: StageLook
    ) {
        _ = time
        _ = calibration
        _ = look

        if autoSpinEnabled && !isDragging {
            yawAngle += dt * 0.22
            if yawAngle > Float.pi * 2.0 {
                yawAngle -= Float.pi * 2.0
            }
        }

        // Uniform user scale anchored at floor y = 0
        scaleNode.localTransform = simd_float4x4(diagonal: SIMD4<Float>(userScale, userScale, userScale, 1.0))

        // Gentle tilt pivoted around sculpture vertical center with floor-clearance lift so tilted models never clip y < 0
        let liftY = sin(abs(pitchAngle)) * normalizedRadius * 0.85
        let halfH = normalizedHeight * 0.5
        let tiltMat = Self.translationMatrix(SIMD3<Float>(0, halfH + liftY, 0))
            * Self.rotationXMatrix(pitchAngle)
            * Self.translationMatrix(SIMD3<Float>(0, -halfH, 0))
        tiltNode.localTransform = tiltMat

        // Turntable Y rotation
        spinnerNode.localTransform = Self.rotationYMatrix(yawAngle)

        // Ensure stage pivot stays synced if geometry changed before rebuild
        if let lastGeometry, lastGeometry != geometry {
            let env = SafeStageEnvelope.sculpture(for: geometry)
            let pivotXZ = SIMD3<Float>(env.center.x, 0.0, env.center.z)
            rootNode.localTransform = Self.translationMatrix(pivotXZ)
            motesNode.localTransform = Self.translationMatrix(-pivotXZ)
        }
    }

    func handleFloorDrag(_ context: StageInteractionContext) -> Bool {
        switch context.phase {
        case .began:
            isDragging = true
            return true
        case .changed:
            isDragging = true
            yawAngle += context.normalizedFloorDelta.x * Float.pi * 1.8
            pitchAngle = min(max(pitchAngle + context.normalizedFloorDelta.y * 1.1, -0.42), 0.42)
            return true
        case .ended:
            isDragging = false
            return true
        }
    }

    // MARK: - Matrix Helpers

    private static func translationMatrix(_ t: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(t.x, t.y, t.z, 1)
        ))
    }

    private static func rotationXMatrix(_ radians: Float) -> simd_float4x4 {
        let c = cos(radians)
        let s = sin(radians)
        return simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, c, s, 0),
            SIMD4<Float>(0, -s, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }

    private static func rotationYMatrix(_ radians: Float) -> simd_float4x4 {
        let c = cos(radians)
        let s = sin(radians)
        return simd_float4x4(columns: (
            SIMD4<Float>(c, 0, -s, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(s, 0, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }
}
