// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package decision

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDeciderFunc(t *testing.T) {
	_, err := DeciderFunc(nil).Decide(t.Context(), Request{})
	require.Error(t, err)

	ctx := t.Context()
	f := DeciderFunc(func(got context.Context, req Request) (Result, error) {
		assert.Equal(t, ctx, got)
		return Result{Model: req.Model}, nil
	})
	out, err := f.Decide(ctx, Request{Model: "test"})
	require.NoError(t, err)
	assert.Equal(t, "test", out.Model)
}
