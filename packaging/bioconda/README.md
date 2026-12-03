# Bioconda recipe

`meta.yaml` is a copy of the Phasis recipe in
[bioconda-recipes](https://github.com/bioconda/bioconda-recipes/tree/master/recipes/phasis).
The package installs `phasis` and `phasis-compare`. The scripts in
`support_scripts/` are not part of it.

## Releasing a new version

1. Tag the release on GitHub (`vX.Y.Z`).
2. Compute the checksum of the tag archive:

   ```bash
   curl -fsSL https://github.com/blakemeyerslab/Phasis/archive/refs/tags/vX.Y.Z.tar.gz | sha256sum
   ```

3. In `meta.yaml`, update `version`, `sha256`, the version check under
   `test`, and any changed requirements. Make the same change in
   `recipes/phasis/meta.yaml` of a bioconda-recipes fork and open a pull
   request. Bioconda's bot may open a version-bump pull request on its own; it
   changes only the version and checksum, so check the requirements and the
   version test.
4. Once the package is published, install it in a new environment and run the
   README example before pointing users to it.

## Testing the recipe locally

Copy the recipe, point its `source` at a local archive with that archive's
checksum, and build it in an environment with `conda-build`:

```bash
conda build /path/to/recipe-copy --no-anaconda-upload \
  --override-channels -c conda-forge -c bioconda
```

Install the result from the local build channel into a new environment:

```bash
conda create -p /path/to/test-env --override-channels \
  -c conda-forge -c bioconda -c file:///path/to/conda-build-output \
  phasis -y
```

See the Bioconda [recipe guidelines](https://bioconda.github.io/contributor/guidelines.html)
and [contribution workflow](https://bioconda.github.io/contributor/workflow.html).
